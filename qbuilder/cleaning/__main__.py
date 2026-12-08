"""Clean the dataset:  python -m qbuilder.cleaning

Reads output_english/ (never modified) and writes data/questions.jsonl,
data/questions_preview.md and data/cleaning_report.json.
"""
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from ..chapters import CHAPTERS, chapter_of
from ..paths import DATA, QUESTIONS, RAW_PAPERS
from ..pattern import CURRENT
from .quality import assess, build_vocab
from .split import split_paper
from .text import join_lines, split_options

# folder -> (pattern name, layout); layouts use the same form as pattern.CURRENT
PATTERNS = {
    "086_Science": ("current_39q", CURRENT),
    "SCIENCE": ("current_39q", CURRENT),
    "SCIENCE (1)": ("current_39q", CURRENT),
    "Science (2)": ("old_30q", [(1, 14, "objective", 1), (15, 24, "short", 3), (25, 30, "long", 5)]),
    "Scince": ("old_15q", [(1, 7, "very_short", 2), (8, 13, "short", 3), (14, 15, "case", 4)]),
}  # The other folders lost their question numbers in OCR, so cannot be split safely.
STATUS_RANK = {"clean": 0, "concept_only": 1, "rejected": 2}


def layout_of(path):
    return PATTERNS[path.relative_to(RAW_PAPERS).parts[0]]


def drops_ones(raw):
    """True if OCR lost most of this paper's "1" digits, making its numbers suspect."""
    body = re.sub(r"<!--.*?-->|\[IMAGE.*?\]|^# .*$", "", raw, flags=re.M)
    digits = Counter(re.findall(r"\d", body))
    return digits["1"] < 0.08 * sum(digits.values())


def split_objective(lines):
    """The 2020 pattern mixes types in Q1-14. Return (type, [lines of each question])."""
    joined = "\n".join(lines)
    if re.match(r"\s*Assertion\s*\(", joined):
        return "assertion_reason", [lines]
    if re.search(r"\d\s?\(a\)|on the basis of your understanding", joined) or len(joined) > 900:
        return "passage", [lines]
    return "objective", [part.split("\n") for part in re.split(r"^\W*OR\W*$", joined, flags=re.M)]


def clean_paper(path, vocab):
    """Yield one record per question in the paper."""
    pattern, layout = layout_of(path)
    raw = path.read_text(encoding="utf-8")
    paper_suspect = drops_ones(raw)
    for number, all_lines, has_image, merged in split_paper(raw, layout[-1][1]):
        base_kind, marks = next((kind, m) for first, last, kind, m in layout if first <= number <= last)
        pieces = [all_lines]
        if base_kind == "objective":
            base_kind, pieces = split_objective(all_lines)
        for lines in pieces:
            kind, options, options_from_ocr = base_kind, None, False
            if kind in ("mcq", "objective"):
                # A single space after "(a)" means OCR, not the PDF text layer.
                options_from_ocr = any(re.match(r"\s*\([aA]\) \S", line) for line in lines)
                lines, options = split_options(lines)
                kind = "mcq" if options or kind == "mcq" else "one_mark"
            question = join_lines(lines)
            chapter, subject = chapter_of(" ".join([question, *(options or [])]))
            rec = {"paper": path.relative_to(RAW_PAPERS).parent.as_posix(), "pattern": pattern, "number": number,
                   "type": kind, "marks": 4 if kind == "passage" else marks,
                   "question": question, "options": options, "chapter": chapter, "subject": subject,
                   "has_choice": "\nOR\n" in question}
            numeric_ocr_options = options_from_ocr and any(re.match(r"\W*\d", o) for o in options or [])
            rec["status"], rec["issues"] = assess(
                rec, has_image=has_image, merged=merged,
                numbers_suspect=paper_suspect or numeric_ocr_options, vocab=vocab)
            yield rec


def dedupe(records):
    """Sets of one paper share questions: keep the best copy and list every source."""
    records = sorted(records, key=lambda r: (STATUS_RANK[r["status"]], len(r["issues"]), r["paper"], r["number"]))
    kept, buckets = [], defaultdict(list)
    for r in records:
        key = re.sub(r"[^a-z0-9]+", " ", (r["question"] + " " + " ".join(r["options"] or [])).lower()).strip()
        words = set(key.split())
        for other, okey, owords in buckets[r["type"]]:
            if len(words & owords) < 0.75 * max(len(words), len(owords), 1):
                continue
            # Different numbers mean a different question, unless OCR mangled one copy.
            if r["status"] == other["status"] == "clean" and re.findall(r"\d+", key) != re.findall(r"\d+", okey):
                continue
            if SequenceMatcher(None, key, okey, autojunk=False).ratio() > 0.9:
                other["also_in"].append(f"{r['paper']} Q{r['number']}")
                break
        else:
            r["also_in"] = []
            kept.append(r)
            buckets[r["type"]].append((r, key, words))
    return [{"id": f"q{i:04d}", **r} for i, r in enumerate(kept, 1)]


def build_report(papers, usable, found, records):
    clean = [r for r in records if r["status"] == "clean"]
    return {
        "papers_total": len(papers), "papers_used": len(usable),
        "papers_skipped_no_question_numbers": len(papers) - len(usable),
        "questions_expected": sum(layout_of(p)[1][-1][1] for p in usable), "questions_found": len(found),
        "duplicates_removed": len(found) - len(records), "unique_questions": len(records),
        "status": Counter(r["status"] for r in records),
        "issues": Counter(i for r in records for i in r["issues"]),
        "clean_by_type": Counter(r["type"] for r in clean),
        "clean_by_chapter": Counter(str(r["chapter"]) for r in clean),
    }


def preview(records):
    """Markdown listing of the clean questions, grouped by chapter."""
    out = ["# Clean questions\n"]
    for chapter in [*CHAPTERS, None]:
        group = [r for r in records if r["status"] == "clean" and r["chapter"] == chapter]
        if group:
            out.append(f"\n## {chapter or 'Chapter not identified'} ({len(group)})\n")
        for r in group:
            out.append(f"\n**{r['id']}** · {r['type']} · {r['marks']} mark(s) · {r['paper']} Q{r['number']}\n\n")
            out.append(r["question"].replace("\n", "\n\n") + "\n")
            out.extend(f"\n- ({letter}) {option}" for letter, option in zip("ABCD", r["options"] or []))
            out.append("\n")
    return "".join(out)


def main():
    papers = sorted(RAW_PAPERS.rglob("*.md"))
    usable = [p for p in papers if p.relative_to(RAW_PAPERS).parts[0] in PATTERNS]
    vocab = build_vocab(p.read_text(encoding="utf-8") for p in papers)
    found = [r for p in usable for r in clean_paper(p, vocab)]
    records = dedupe(found)
    report = json.dumps(build_report(papers, usable, found, records), indent=2, ensure_ascii=False)

    DATA.mkdir(exist_ok=True)
    QUESTIONS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    (DATA / "cleaning_report.json").write_text(report, encoding="utf-8")
    (DATA / "questions_preview.md").write_text(preview(records), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

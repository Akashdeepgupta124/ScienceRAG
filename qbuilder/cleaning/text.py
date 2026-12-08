"""Repairs OCR text: symbols, stray marks, wrapped lines and MCQ options."""
import re

# Symbol-font characters that were extracted as private-use code points.
SYMBOLS = {0xF057: "Ω", 0xF0AE: "→", 0xF0B4: "×", 0xF02D: "−", 0xF0D0: "∠", 0xF0D7: "·",
           0xF0B0: "°", 0xF0BE: "", 0xF06D: "μ", 0xF06E: "ν", 0xF070: "π", 0xF02C: ",",
           0xF028: "(", 0xF029: ")", 0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"',
           0x2219: "·"}

TRAILING_MARKS = re.compile(r"(?<=\S)\s{4,}[\d½]+(?:\s*[+×x]\s*[\d½]*)*\s*(?:=\s*\d+)?\s*$")
MARKER = {"A": r"[Aa]", "B": r"[Bb8]", "C": r"[Cc0©]", "D": r"[Dd09]"}


def tidy(s):
    """Fix the scan faults that have only one sensible reading."""
    s = s.replace("''", '"')
    s = re.sub(r"(?<!\S)\|(?= (?:hour|minute|second|g|kg|cm|m|mL|V|A|W)\b)", "1", s)
    s = re.sub(r"(?<!\S)[|_]+(?!\S)|(?<=[a-z)])_(?=[\s:])", " ", s)       # stray rules from the scan
    s = re.sub(r"(?<!\w)G(i{1,2}|v)\)", r"(i\1)", s)                      # "Gii)" -> "(iii)"
    s = re.sub(r"\b([Ii])na\b", r"\1n a", re.sub(r"\bisa\b", "is a", s))
    s = re.sub(r"\b([A-D])and([A-D])\b", r"\1 and \2", re.sub(r"\bIfa\b", "If a", s))
    s = re.sub(r"(?<=[:a-z]) \]$|(?<=[.?]) [1-5']$", "", s)
    s = re.sub(r"(\d) (?=resistor\b)", r"\1 Ω ", s)                      # "3 resistor" lost its ohm sign
    s = re.sub(r"(rate of|cost of(?: around)?|priced at) < ?(?=\d)", r"\1 ₹ ", s)
    return re.sub(r"\s+([,;.])(?!\d)", r"\1", re.sub(r"[ \t]+", " ", s)).strip()


def clean_option(raw):
    """Strip trailing marks and page numbers from one option."""
    text = tidy(TRAILING_MARKS.sub("", raw.rstrip()).replace("\n", " "))
    return re.sub(r"(?<=[a-z]{3}) \d$", "", text)


def split_options(lines):
    """Return (stem_lines, [A, B, C, D]) or (lines, None)."""
    starts = [i for i, l in enumerate(lines) if re.match(r"\s*\(\s*[Aa]\s*\)", l)]
    for i in reversed(starts):
        block, pos, marks = "\n".join(lines[i:]), 0, []
        for letter in "ABCD":
            m = re.compile(r"(?:^|(?<=\s))\(?\s*" + MARKER[letter] + r"\s*\)\s*", re.M).search(block, pos)
            if not m:
                break
            marks.append(m)
            pos = m.end()
        if len(marks) == 4:
            ends = [m.start() for m in marks[1:]] + [len(block)]
            return lines[:i], [clean_option(block[m.end():end]) for m, end in zip(marks, ends)]
    return lines, None


def join_lines(lines):
    """Unwrap hard-wrapped lines, keeping sub-parts, OR and paragraphs separate."""
    out, fresh = [], True
    for line in lines:
        s = tidy(TRAILING_MARKS.sub("", line))
        if not s:
            fresh = True
        elif re.fullmatch(r"#* ?OR", s):
            out.append("OR")
            fresh = True
        elif out and not fresh and not re.match(r"\((?:[a-hA-H]|[ivxIVX]+)\)|Assertion|Reason", s):
            out[-1] += " " + s
        elif out and fresh and out[-1] != "OR" and re.match(r"[a-z]", s) and not re.search(r"[.?:]$", out[-1]):
            out[-1] += " " + s
            fresh = False
        else:
            out.append(s)
            fresh = False
    text = "\n".join(out)
    # "Gi)" can be (i) or (ii); tidy() assumes (ii), so undo that when no (i) came first.
    if text.count("(ii)") > 1 and "(i)" not in text:
        text = text.replace("(ii)", "(i)", 1)
    return text

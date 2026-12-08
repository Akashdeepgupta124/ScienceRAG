"""Decides how far each question can be trusted.

clean         text is trustworthy
concept_only  topic and wording usable, but numbers, formulas or options are
              damaged, or a figure is needed
rejected      truncated, garbled, or merged with a neighbouring question
"""
import re
from collections import Counter

from .text import split_options

FIGURE_WORDS = re.compile(
    r"(?:figure|diagram|circuit|graph|table|set-?up|image|structures?|picture|flow ?chart)s?"
    r"[^.?]{0,40}\b(?:given|shown|below|above)\b"
    r"|\b(?:given|following|shown in the|above)\s+(?:\w+\s+){0,2}"
    r"(?:figure|diagram|circuit|graph|table|set-?up|picture)\b|as shown\b", re.I)
FORMULA = r"(?:\d?(?:[A-Z][a-z]?\d*|\((?:[A-Z][a-z]?\d*)+\)\d*){2,})"
# Rare but genuine words that look like a longer word with its end cut off.
REAL_WORDS = {"consume", "electro", "fore", "involve", "pesticide", "placement",
              "presented", "producing", "secrete", "serve", "serves", "vice"}


def lost_arrow(text):
    """Equations whose arrow vanished: 'CaO + H2O Ca(OH)2', 'Ethanol Ethene'."""
    if re.search(r"→|->|—>|=", text):
        return False
    return bool(re.search(rf"\+ ?{FORMULA} \d?[A-Z][A-Za-z0-9()]*(?:\s|$)|\+ ?[A-Z][a-z]? {FORMULA}", text)
                or re.search(r"(?:^|\) )(?:Eth|Prop|Meth)\w+(?: acid)? (?:Eth|Prop|Meth|Chloro)\w+", text, re.M)
                or re.search(r"\bC [CH] bond", text))


def damaged_science(text):
    """Numbers or formulas that show known OCR faults."""
    return bool(re.search(
        r"(?<![\d.·])0+\s?(?:%|cm|mm|m\b|V\b|A\b|W\b|Ω|J\b|g\b|mL|s\b|D\b|kg|hours?|minutes?)"  # 100% -> 00%
        r"|(?<![\w.·])0\d+(?![\d.])|[A-Z][a-z]?,[A-Z(]|\b[A-Z][a-z]?[A-Z],"                     # H,O  SO,
        r"|\bl[:.]\d|\d-t?\d+ to|(?<![\d-])\d-\d\d (?:ampere|A|V|cm|m)\b|\(\d\) ?[;,]|\b[A-Z][a-z]?\(\d\);|KCI|@|\^"
        r"|\d 10\d+ (?:m|C|J|Ω|ohm)|\bare and\b"                                              # lost × or fraction
        r"|—_|_,|»|¢|§|¥|®|™|\+\]|\b\d+[A-Za-z]{0,2}\d*\[\?", text))


def build_vocab(texts):
    """Word counts, plus the clipped forms of every common word."""
    count = Counter(w for t in texts for w in re.findall(r"[a-z]{4,}", t))
    parts = set()
    for w, n in count.items():
        if n >= 12 and len(w) >= 6:
            parts.update({w[:-1], w[:-2], w[1:], w[2:]} - {re.sub(r"(s|es|d|ed|ly|al|er|ic)$", "", w)})
    return {"count": count, "common_parts": parts}


def clipped_words(text, vocab):
    """Words seen once or twice that are a common word with an end cut off."""
    common = vocab["common_parts"]
    return [w for w in re.findall(r"[a-z]{4,}", text)
            if vocab["count"][w] <= 2 and w in common and w not in REAL_WORDS]


def parts_missing(text):
    """True if sub-parts skip a letter, e.g. (c) with no (a), or a dangling OR."""
    if re.search(r"(?:^|\n)OR\s*$|^OR\n", text):
        return True
    seen = set()
    for letter in re.findall(r"^\(([a-e])\)", text, re.M):
        if letter != "a" and chr(ord(letter) - 1) not in seen and f"({chr(ord(letter) - 1)})" not in text:
            return True
        seen.add(letter)
    return bool(re.search(r"^\([a-e]\) (?:by|and|of|in|with|to)\b", text, re.M))


def asks_something(text):
    """Written questions need a question mark or an instruction verb."""
    return bool(re.search(
        r"\?|\b(?:what|why|how|which|name|state|list|write|draw|explain|define|give|giving|find|calculate|identify|"
        r"justify|differentiate|distinguish|describe|show|mention|compare|construct|determine|discuss|illustrate|"
        r"suggest|select|classify|arrange|design|trace|derive|label|prove|complete|balance|carry out|answer|"
        r"express|predict|comment|establish|enlist|categori[sz]e|match|choose|observe|support|prepare)\b", text, re.I))


def full_text(rec):
    return rec["question"] + "\n" + "\n".join(rec["options"] or [])


def is_garbled(full):
    odd = len(re.findall(r"[^\w\s.,;:?!'\"()/%+\-–—→×·°Ω=−μ½&]", full))
    return full.count("[?]") >= 3 or odd > 0.04 * len(full) + 2


def has_text_gap(rec):
    """A word or statement vanished: 'atomic number of X is.', an empty '(b)'."""
    text = rec["question"]
    return bool(
        re.search(r"\b(?:is|are|number|of)\s?\.(?:\s|$)|non- ?(?:\n|$)|\([a-h]\)\s*(?:\n|$)", text)
        or (rec["type"] == "mcq" and re.fullmatch(r"(?:Consider|Study|Read) the following[\w ]*\W*", text)))


def fatal_issues(rec, merged):
    """Problems that make a question unusable."""
    text, full, kind = rec["question"], full_text(rec), rec["type"]
    has_stray_assertion = (kind != "assertion_reason" and "Reason" in full
                           and re.search(r"Assertion\s*\(|labelled", full))
    written = kind not in ("mcq", "assertion_reason")
    checks = {
        "merged_with_next_question": merged or has_stray_assertion or (kind == "very_short" and len(text) > 900),
        "too_short": len(text) < 25 and not (rec["options"] and len(text) >= 12),
        "start_missing": re.match(r"(?!pH|p-)[a-z]", text),
        "garbled": is_garbled(full),
        "assertion_or_reason_missing": kind == "assertion_reason" and not re.search(r"Assertion.*Reason", text, re.S),
        "case_incomplete": kind == "case" and len(text) < 250,
        "text_missing": has_text_gap(rec),
        "parts_missing": written and parts_missing(text),
        "no_question_asked": written and not asks_something(text),
        "hindi_font_residue": re.search(r"\b(?:hao|nrbo|Jmob)\b", full),
        "two_questions_joined": (kind == "mcq" and rec["options"] and rec["pattern"] != "current_39q"
                                 and split_options(text.split("\n"))[1]),
    }
    return [name for name, failed in checks.items() if failed]


def partial_issues(rec, has_image, numbers_suspect, vocab):
    """Problems that leave the topic and wording usable."""
    text, full, kind = rec["question"], full_text(rec), rec["type"]
    options = rec["options"] or []
    damaged = damaged_science(full) or any(re.fullmatch(r"0+( \w+)?", o) for o in options)
    checks = {
        "unreadable_characters": "[?]" in full and not is_garbled(full),
        "options_unreadable": ((kind == "mcq" and not options)
                               or (kind == "one_mark" and re.search(r"^\([aA]\)|:$", text, re.M))),
        "options_damaged": kind == "mcq" and options and (not all(options) or len({o.lower() for o in options}) < 4),
        "needs_figure": has_image or FIGURE_WORDS.search(text),
        "structural_formula_flattened": re.search(r"\b[HCO](?: [HCO]){2,}\b|^H O$|^O$", text, re.M),
        "equation_arrow_lost": lost_arrow(text),
        "clipped_words": clipped_words(full, vocab),
        "end_missing": (kind != "mcq" and re.search(r"[a-z,]$", text)
                        and not re.search(r"\([a-z]+\)[^\n]*$", text)),
        "damaged_numbers_or_formula": damaged,
        "numbers_unverified": not damaged and numbers_suspect and re.search(r"\d", full),
    }
    return [name for name, failed in checks.items() if failed]


def assess(rec, *, has_image, merged, numbers_suspect, vocab):
    """Return (status, issues) for one question."""
    fatal = fatal_issues(rec, merged)
    partial = partial_issues(rec, has_image, numbers_suspect, vocab)
    status = "rejected" if fatal else "concept_only" if partial else "clean"
    return status, fatal + partial

"""Splits a paper into questions, recovering question numbers damaged by OCR."""
import re

from .text import SYMBOLS

GAP_PENALTY = 0.6  # cost of each question number that was never found

NUM_LINE = re.compile(r"^\s{0,7}([\dlIi|\]\[JOo?]{1,5})\s?[.,]+_?(?:\s+(.*))?$")
BOILERPLATE = re.compile(
    r"^(?:(?:for )?(?:q\. ?nos?\.?|questions? (?:nos?\.?|numbers?))\s*[\d\[\]|lI?]+\s*(?:to|-|—|–)\s*\d+"
    r"|the following questions are (?:source|case)"
    r"|select and write|this section has|for question numbers? \d+ and \d+)", re.I)
SECTION = re.compile(r"^#*\s*section\b", re.I)
# Page furniture, paper codes and residue of the Hindi half of the paper.
JUNK = re.compile(
    r"^(?:\*?\[?\s*P\.? ?T\.? ?O\.?.*|#+ (?!OR\b).*|\*[^*]{1,12}\*|\^mJ.*|~+|page \d+.*"
    r"|[34]\d?[-/_.]\d?[-/_.]?\d?|\d\d-3\d\(.*|.*PwauXma.*|\d{1,2}\(B\)|[|_~\W\d]{1,6})$", re.I)


def number_score(token, n):
    """How plausible is it that OCR read question number n as this token?"""
    t = re.sub(r"[lIi|\]\[J]", "1", token).replace("O", "0").replace("o", "0")
    s = str(n)
    if t == s:
        return 3.0
    if t.replace("?", "") == s.replace("1", "") and "1" in s and s.replace("1", ""):
        return 2.4  # the dropped-"1" fault: 10 -> 0, 21 -> 2
    if len(t) == len(s) == 2 and (t[1] == s[1] or t[0] == s[0]):
        return 1.0
    if len(s) == 2 and t == s[1]:
        return 1.0
    return 0.0


def align(cands, total):
    """Assign increasing question numbers to candidate lines (dynamic programming)."""
    best = {(-1, 0): (0.0, None)}
    for i, (_, token) in enumerate(cands):
        for n in range(1, total + 1):
            score = number_score(token, n)
            if not score:
                continue
            options = [(v + score - GAP_PENALTY * (n - pn - 1), (pi, pn))
                       for (pi, pn), (v, _) in best.items() if pi < i and pn < n]
            best[(i, n)] = max(options, key=lambda x: x[0])
    key = max(best, key=lambda k: best[k][0] - GAP_PENALTY * (total - k[1]))
    path = []
    while key and key[0] >= 0:
        path.append((cands[key[0]][0], key[1]))
        key = best[key][1]
    return path[::-1]


def first_question_line(lines):
    """Index where Section A starts, skipping the cover page and instructions."""
    for i, line in enumerate(lines):
        s = line.strip()
        if re.match(r"select and write", s, re.I):
            return i
        if SECTION.match(s) and re.search(r"section\s*[-—–]*\s*[A&4]?\s*$", s, re.I):
            return i
    return 0


def split_paper(text, total):
    """Yield (number, lines, has_image, merged) for each question found."""
    lines = re.sub(r"<!--.*?-->", "", text).translate(SYMBOLS).splitlines()
    start = first_question_line(lines)
    cands = [(i, m.group(1)) for i, line in enumerate(lines) if i >= start and (m := NUM_LINE.match(line))]
    path = align(cands, total)
    for k, (i, n) in enumerate(path):
        end, nxt = (path[k + 1] if k + 1 < len(path) else (len(lines), total + 1))
        body = [NUM_LINE.match(lines[i]).group(2) or ""]
        image = cut = False
        for line in lines[i + 1:end]:
            s = line.strip()
            if SECTION.match(s) or BOILERPLATE.match(s.lstrip("# ")):
                cut = True
                break
            if s.startswith("[IMAGE"):
                image = True
            elif not JUNK.match(s):
                body.append(line.rstrip())
        # If the next number was never found, its text is glued to this question,
        # unless a section heading already ended it.
        yield n, body, image, nxt != n + 1 and not cut

from collections import Counter

from qbuilder.cleaning import quality, split, text

VOCAB = {"count": Counter(), "common_parts": set()}


def rec(question, kind="short", options=None):
    return {"question": question, "type": kind, "options": options, "pattern": "current_39q"}


def assess(record):
    return quality.assess(record, has_image=False, merged=False, numbers_suspect=False, vocab=VOCAB)


def test_numbers_recovered_when_ocr_drops_ones():
    tokens = ["l", "2", "3", "4", "5", "6", "7", "8", "9", "0", "ll", "2", "3", "4"]
    path = split.align(list(enumerate(tokens)), 14)
    assert [n for _, n in path] == list(range(1, 15))


def test_missing_number_marks_question_as_merged():
    paper = "## SECTION A\n1. First question here ?\n2. Second question here ?\nlost number\n4. Fourth question ?\n"
    merged = {n: m for n, _, _, m in split.split_paper(paper, 4)}
    assert merged == {1: False, 2: True, 4: False}


def test_two_column_and_misread_options():
    stem, options = text.split_options(["Pick one :", "(a) red   (8) blue", "(c) green  (9) pink"])
    assert stem == ["Pick one :"] and options == ["red", "blue", "green", "pink"]


def test_lost_digit_is_flagged_not_trusted():
    status, issues = assess(rec("An object is placed 0 cm from a mirror. Find the image."))
    assert status == "concept_only" and "damaged_numbers_or_formula" in issues


def test_good_question_is_clean():
    assert assess(rec("Why is blood circulation in humans called double circulation ?")) == ("clean", [])


def test_lost_arrow():
    assert quality.lost_arrow("(1) CaO + H2O Ca(OH)2")
    assert not quality.lost_arrow("CaO + H2O → Ca(OH)2")


def test_missing_parts():
    assert quality.parts_missing("Passage text.\n(c) Name two animals.")
    assert quality.parts_missing("(a) Name the group.\nOR")
    assert not quality.parts_missing("(a) (i) Name it.\nOR\n(a) (ii) Draw it.\n(b) Why ?\n(c) How ?")
    assert not quality.asks_something("Consider the following salts :\n(i) YCl (ii) NH4X (iii) ZCO3")

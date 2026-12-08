import random

import pytest

from qbuilder import generate as g
from qbuilder.bank import Question
from qbuilder.pattern import CURRENT
from qbuilder.plan import Slot
from qbuilder.retrieve import Context

PAST = Question(id="q1", type="mcq", marks=1, chapter="Electricity", subject="physics",
                question="State Ohm's law.", options=(), source="")
MCQ = {"question": "Total of 2 Ω and 3 Ω in series ?", "solution": "2 + 3 = 5", "correct": "5 Ω",
       "wrong": ["1 Ω", "6 Ω", "1.2 Ω"]}


def context(kind, marks=1):
    return Context(Slot(1, kind, marks, "Electricity", "physics"), style=[PAST], topic=[])


def assertion_reason(assertion, reason, explains=False):
    reply = {"assertion": "a", "reason": "r", "solution": "s", "assertion_true": assertion,
             "reason_true": reason, "reason_explains": explains}
    return g.build_draft(context("assertion_reason"), reply, random.Random(0)).answer


def test_part_marks_match_the_board_pattern():
    board = {kind: marks for _, _, kind, marks in CURRENT}
    assert all(sum(parts) == board[kind] for kind, parts in g.PART_MARKS.items())


@pytest.mark.parametrize("seed", range(10))
def test_answer_letter_follows_the_shuffle(seed):
    draft = g.build_draft(context("mcq"), MCQ, random.Random(seed))
    assert draft.options["ABCD".index(draft.answer)] == "5 Ω"


def test_assertion_reason_letter_comes_from_the_verdict():
    assert assertion_reason(True, True, explains=True) == "A"
    assert assertion_reason(True, True) == "B"
    assert assertion_reason(True, False) == "C"
    assert assertion_reason(False, True) == "D"
    with pytest.raises(ValueError):
        assertion_reason(False, False)


@pytest.mark.parametrize("change", [{"wrong": ["5 Ω", "1 Ω", "2 Ω"]}, {"solution": "Wait, this contradicts it."}])
def test_faulty_replies_are_refused(change):
    with pytest.raises(ValueError):
        g.build_draft(context("mcq"), MCQ | change, random.Random(0))


def test_reasoning_is_written_before_the_answer():
    assert list(g.schema_for("mcq")["properties"]) == ["question", "solution", "correct", "wrong"]
    part = g.schema_for("long")["properties"]["parts"]["items"]
    assert list(part["properties"]) == ["question", "working", "answer"]


def test_retries_then_gives_up(monkeypatch):
    replies = iter([MCQ | {"solution": "Let me recheck."}, MCQ])
    monkeypatch.setattr(g.ollama, "chat_json", lambda *args, **kwargs: next(replies))
    assert g.generate(context("mcq"), random.Random(0)).stem == MCQ["question"]

    monkeypatch.setattr(g.ollama, "chat_json", lambda *args, **kwargs: MCQ | {"wrong": ["5 Ω"] * 3})
    with pytest.raises(ValueError):
        g.generate(context("mcq"), random.Random(0))

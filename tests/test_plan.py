from collections import Counter

import pytest

from qbuilder.bank import Question
from qbuilder.pattern import CURRENT, scale
from qbuilder.plan import make_plan

SUBJECTS = {"chemistry": 4, "biology": 5, "physics": 4}
BANK = [Question(id="", type=kind, marks=marks, chapter=f"{subject} {n}", subject=subject,
                 question="", options=(), source="")
        for subject, chapters in SUBJECTS.items() for n in range(chapters) for _, _, kind, marks in CURRENT]


def test_scaling_keeps_the_mix():
    assert Counter(kind for kind, _ in scale(10)) == {
        "mcq": 4, "assertion_reason": 1, "very_short": 1, "short": 2, "long": 1, "case": 1}
    assert sum(marks for _, marks in scale(39)) == 80


@pytest.mark.parametrize("seed", range(50))
def test_plan_is_balanced_without_repeats(seed):
    plan = make_plan(BANK, seed=seed)
    marks = Counter()
    for slot in plan:
        marks[slot.subject] += slot.marks
    assert [slot.number for slot in plan] == list(range(1, 11))
    assert len({slot.chapter for slot in plan}) == 10
    assert max(marks.values()) - min(marks.values()) <= 2


def test_seed_repeats_a_plan():
    assert make_plan(BANK, seed=3) == make_plan(BANK, seed=3)


def test_only_uses_chapters_with_examples():
    bank = [q for q in BANK if q.type != "case" or q.chapter == "physics 2"]
    assert next(s for s in make_plan(bank, seed=1) if s.type == "case").chapter == "physics 2"


def test_too_many_questions_is_refused():
    with pytest.raises(ValueError):
        make_plan(BANK, total=14)

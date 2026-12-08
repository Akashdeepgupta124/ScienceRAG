"""Plan a paper: choose the type, marks and chapter of every question.

    python -m qbuilder.plan --seed 7
"""
import argparse
import random
from collections import Counter
from dataclasses import dataclass

from .bank import load_bank
from .pattern import scale


@dataclass(frozen=True)
class Slot:
    number: int
    type: str
    marks: int
    chapter: str
    subject: str


def make_plan(bank, total=10, seed=None):
    """Return `total` slots with balanced subjects and no repeated chapter.

    The biggest questions are placed first, each in the subject with the fewest
    marks so far. Chapters with more past questions of that type are likelier.
    """
    rng = random.Random(seed)
    subject_of = {q.chapter: q.subject for q in bank}
    if total > len(subject_of):
        raise ValueError(f"Cannot plan {total} questions from {len(subject_of)} chapters without repeats.")
    examples = Counter((q.type, q.chapter) for q in bank)
    subject_marks = Counter()
    unused = sorted(subject_of)
    slots = []

    for number, (kind, marks) in sorted(enumerate(scale(total), 1), key=lambda item: -item[1][1]):
        options = [c for c in unused if examples[kind, c]]
        if not options:
            raise ValueError(f"No unused chapter has a past {kind} question.")
        fewest = min(subject_marks[subject_of[c]] for c in options)
        options = [c for c in options if subject_marks[subject_of[c]] == fewest]
        chapter = rng.choices(options, [examples[kind, c] for c in options])[0]

        unused.remove(chapter)
        subject_marks[subject_of[chapter]] += marks
        slots.append(Slot(number, kind, marks, chapter, subject_of[chapter]))
    return sorted(slots, key=lambda slot: slot.number)


def main():
    parser = argparse.ArgumentParser(description="Plan a question paper.")
    parser.add_argument("--seed", type=int, help="repeat a plan exactly")
    plan = make_plan(load_bank(), seed=parser.parse_args().seed)

    for slot in plan:
        print(f"Q{slot.number:<3} {slot.type:<17} {slot.marks}m  {slot.subject:<10} {slot.chapter}")
    by_subject = Counter()
    for slot in plan:
        by_subject[slot.subject] += slot.marks
    print(f"\nTotal {by_subject.total()} marks: " + ", ".join(f"{s} {m}" for s, m in sorted(by_subject.items())))


if __name__ == "__main__":
    main()

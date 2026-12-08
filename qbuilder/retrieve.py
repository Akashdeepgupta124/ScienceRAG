"""Find the past questions that each planned question will be based on.

    python -m qbuilder.retrieve --seed 7

A random past question (the anchor) fixes the idea to be tested. The search
then gathers questions close to it, in two roles:

  style  same type, to show the format       (the anchor comes first)
  topic  same chapter, to show the content   (any other type)
"""
import argparse
import random
from dataclasses import dataclass

from .bank import Question
from .plan import Slot, make_plan
from .search import QuestionSearch
from .trace import span

STYLE_EXAMPLES = 3
TOPIC_EXAMPLES = 4


@dataclass(frozen=True)
class Context:
    slot: Slot
    style: list[Question]
    topic: list[Question]


def retrieve(slot, engine, rng):
    """Gather the context for one slot."""
    with span("retrieve", chapter=slot.chapter, type=slot.type) as s:
        context = find_context(slot, engine, rng)
        anchor = context.style[0]
        s.set(anchor=anchor.id, borrowed=sum(q.chapter != slot.chapter for q in context.style), **{
            role: [{"id": q.id, "similarity": round(engine.similarity(anchor, q), 3)} for q in questions]
            for role, questions in (("style", context.style[1:]), ("topic", context.topic))})
        return context


def find_context(slot, engine, rng):
    anchor = rng.choice([q for q in engine.questions if (q.type, q.chapter) == (slot.type, slot.chapter)])
    idea = anchor.text.split("\nOR\n")[0]  # the alternative after OR is often a different idea

    def same_type(in_chapter):
        return lambda q: q != anchor and q.type == slot.type and (q.chapter == slot.chapter) == in_chapter

    style = [anchor, *engine.search(idea, STYLE_EXAMPLES - 1, same_type(in_chapter=True))]
    if len(style) < STYLE_EXAMPLES:  # few case questions per chapter: borrow the format from others
        style += engine.search(idea, STYLE_EXAMPLES - len(style), same_type(in_chapter=False))
    topic = engine.search(idea, TOPIC_EXAMPLES, lambda q: q.type != slot.type and q.chapter == slot.chapter)
    return Context(slot, style, topic)


def retrieve_all(plan, engine, seed=None):
    rng = random.Random(seed)
    return [retrieve(slot, engine, rng) for slot in plan]


def main():
    parser = argparse.ArgumentParser(description="Show the past questions behind each planned question.")
    parser.add_argument("--seed", type=int, help="repeat a paper exactly")
    seed = parser.parse_args().seed

    engine = QuestionSearch.from_bank()
    for context in retrieve_all(make_plan(engine.questions, seed=seed), engine, seed):
        slot = context.slot
        print(f"\nQ{slot.number}  {slot.type}, {slot.marks}m, {slot.chapter}")
        for role, questions in (("style", context.style), ("topic", context.topic)):
            for q in questions:
                print(f"  {role}  {q.id}  {q.question[:100]!r}")


if __name__ == "__main__":
    main()

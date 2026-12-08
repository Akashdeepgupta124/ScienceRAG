"""The whole pipeline: plan a paper, then retrieve and write each question.

    python -m qbuilder.paper --seed 7 --only 1 6 10
"""
import argparse
import random
from dataclasses import asdict

from . import gpu
from .generate import answer_text, generate, question_text, render
from .plan import make_plan
from .retrieve import retrieve
from .search import QuestionSearch
from .trace import span


def write_question(slot, engine, anchor_rng, rng):
    """Write one question. Raises ValueError if the model cannot produce a usable one."""
    with span("question", **asdict(slot)) as s:
        context = retrieve(slot, engine, anchor_rng)
        draft = generate(context, rng)
        s.detail.update(
            question=question_text(draft), answer=answer_text(draft),
            contexts=[{"id": q.id, "source": q.source, "role": role, "text": q.text}
                      for role, questions in (("style", context.style), ("topic", context.topic)) for q in questions])
        return draft


def write_paper(engine, seed, only=None):
    """Yield the plan, then a (slot, draft, error) for each question."""
    with gpu.watch(), span("paper", seed=seed):
        plan = make_plan(engine.questions, seed=seed)
        yield plan
        anchor_rng, rng = random.Random(seed), random.Random(seed)
        for slot in plan:
            if not only or slot.number in only:
                yield attempt(slot, engine, anchor_rng, rng)


def rewrite_question(engine, seed, number, attempt_number):
    """Write one question of a paper again, starting from a different past question."""
    with gpu.watch(), span("rewrite", seed=seed, number=number):
        slot = make_plan(engine.questions, seed=seed)[number - 1]
        rng = random.Random(f"{seed}-{number}-{attempt_number}")
        return attempt(slot, engine, rng, rng)


def attempt(slot, engine, anchor_rng, rng):
    try:
        return slot, write_question(slot, engine, anchor_rng, rng), None
    except ValueError as error:
        return slot, None, str(error)


def main():
    parser = argparse.ArgumentParser(description="Generate a paper with its answers.")
    parser.add_argument("--seed", type=int, default=random.randrange(10**9), help="repeat a paper")
    parser.add_argument("--only", type=int, nargs="+", help="question numbers to generate (default: all)")
    args = parser.parse_args()

    print(f"Paper {args.seed}\n")
    results = write_paper(QuestionSearch.from_bank(), args.seed, args.only)
    next(results)  # the plan
    for slot, draft, error in results:
        print(render(draft) if draft else f"Q{slot.number}. Not written: {error}", end="\n\n", flush=True)


if __name__ == "__main__":
    main()

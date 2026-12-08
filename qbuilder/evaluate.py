"""Score the generated questions: two quick checks, then RAGAS.

    python -m qbuilder.evaluate --limit 10

Scores are saved one by one, so a stopped evaluation continues where it ended.
"""
import argparse
import json
import math
import time
from dataclasses import dataclass

from . import gpu, ollama
from .chapters import chapter_of
from .embeddings import embed_documents
from .judge import ragas_metrics
from .search import QuestionSearch
from .trace import execute, save_score, span


@dataclass(frozen=True)
class Sample:
    """A generated question, as the metrics see it."""
    id: str
    number: int
    type: str
    chapter: str
    question: str
    answer: str
    contexts: list[str]


def checks(engine):
    """Scores that need no judge."""
    def novelty(sample):
        """0 = the same as a past question."""
        [(_, similarity)] = engine.store.nearest(embed_documents([sample.question])[0], k=1)
        return 1 - similarity

    return {
        "novelty": novelty,
        "on_chapter": lambda s: float(chapter_of(f"{s.question}\n{s.answer}")[0] == s.chapter),
    }


def pending(metrics, limit):
    """The newest questions that lack a score, each with the metrics it lacks."""
    done = {(row["question"], row["metric"]) for row in execute("SELECT question, metric FROM scores")}
    work = []
    for row in execute("SELECT id, attributes, detail FROM spans "
                       "WHERE name = 'question' AND status = 'ok' ORDER BY started DESC"):
        missing = [metric for metric in metrics if (row["id"], metric) not in done]
        if missing and len(work) < limit:
            slot, detail = json.loads(row["attributes"]), json.loads(row["detail"])
            work.append((Sample(row["id"], slot["number"], slot["type"], slot["chapter"], detail["question"],
                                detail["answer"], [c["text"] for c in detail["contexts"]]), missing))
    return work


def measure(metric, sample):
    """Return (value, error). No usable verdict is an error, not a zero."""
    try:
        value = metric(sample)
        error = None if math.isfinite(value) else "The judge gave no usable verdict."
    except Exception as exception:  # RAGAS can fail in many ways on a small model's replies
        value, error = None, str(exception) or type(exception).__name__
    if error:
        ollama.call("version")  # RAGAS hides connection errors: stop here if Ollama is off
        return None, error
    return float(value), None


def evaluate(engine, limit):
    """Yield each score as it is saved."""
    metrics = checks(engine) | ragas_metrics()
    work = pending(metrics, limit)
    total, done = sum(len(missing) for _, missing in work), 0
    if not total:
        return
    with gpu.watch(), span("evaluation", questions=len(work)):
        for sample, missing in work:
            with span("evaluate", question=sample.id, number=sample.number, type=sample.type, chapter=sample.chapter):
                for name in missing:
                    clock = time.perf_counter()
                    with span("metric", metric=name) as s:
                        value, error = measure(metrics[name], sample)
                        s.set(value=value, problem=error)
                    save_score(sample.id, name, value, error, time.perf_counter() - clock)
                    done += 1
                    yield {"done": done, "total": total, "number": sample.number, "type": sample.type,
                           "metric": name, "value": value, "error": error}


def main():
    parser = argparse.ArgumentParser(description="Score the newest questions that have no scores yet.")
    parser.add_argument("--limit", type=int, default=10, help="number of questions (default: 10)")
    for s in evaluate(QuestionSearch.from_bank(), parser.parse_args().limit):
        result = f"{s['value']:.2f}" if s["error"] is None else f"no score ({s['error'][:80]})"
        print(f"{s['done']:3}/{s['total']}  Q{s['number']:<3}{s['type']:17}{s['metric']:18}{result}", flush=True)


if __name__ == "__main__":
    main()

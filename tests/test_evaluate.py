import pytest

pytest.importorskip("ragas")

from pydantic import BaseModel

from qbuilder import evaluate, judge, ollama
from qbuilder.trace import execute, span


def write_question(number):
    with span("question", number=number, type="mcq", marks=1, chapter="Electricity", subject="physics") as s:
        s.detail.update(question="Q", answer="A", contexts=[{"id": "q1", "role": "style", "text": "past"}])


@pytest.fixture
def scores(monkeypatch):
    """Two metrics: one works, the other never gives a verdict."""
    monkeypatch.setattr(evaluate, "checks", lambda engine: {"good": lambda sample: 0.5})
    monkeypatch.setattr(evaluate, "ragas_metrics", lambda: {"unclear": lambda sample: float("nan")})
    monkeypatch.setattr(evaluate.gpu, "read", lambda: None)
    monkeypatch.setattr(ollama, "call", lambda *args, **kwargs: {})


def test_saves_scores_once_and_a_missing_verdict_is_not_zero(scores):
    write_question(1)
    assert len(list(evaluate.evaluate(None, limit=5))) == 2
    saved = {row["metric"]: row for row in execute("SELECT * FROM scores")}
    assert saved["good"]["value"] == 0.5 and saved["good"]["error"] is None
    assert saved["unclear"]["value"] is None and saved["unclear"]["error"]
    assert list(evaluate.evaluate(None, limit=5)) == []


def test_a_stopped_evaluation_continues(scores):
    write_question(1)
    results = evaluate.evaluate(None, limit=5)
    assert next(results)["metric"] == "good"
    results.close()
    assert [r["metric"] for r in evaluate.evaluate(None, limit=5)] == ["unclear"]


def test_limit_takes_the_newest(scores):
    write_question(1)
    write_question(2)
    assert {r["number"] for r in evaluate.evaluate(None, limit=1)} == {2}


def test_an_ollama_failure_is_not_saved_as_a_score(scores, monkeypatch):
    def off(*args, **kwargs):
        raise ollama.OllamaError("off")

    write_question(1)
    monkeypatch.setattr(ollama, "call", off)
    with pytest.raises(ollama.OllamaError):
        list(evaluate.evaluate(None, limit=5))
    assert [row["metric"] for row in execute("SELECT metric FROM scores")] == ["good"]


def test_judge_replies_are_validated(monkeypatch):
    class Verdict(BaseModel):
        rating: int

    monkeypatch.setattr(ollama, "chat_json", lambda *args, **kwargs: {"rating": 2})
    assert judge.LocalJudge().generate("prompt", Verdict).rating == 2
    monkeypatch.setattr(ollama, "chat_json", lambda *args, **kwargs: {"rating": "high"})
    with pytest.raises(ValueError):
        judge.LocalJudge().generate("prompt", Verdict)

import json

import pytest

from qbuilder import report
from qbuilder.bank import Question
from qbuilder.trace import execute, save_score, span

SLOT = {"type": "mcq", "chapter": "Electricity"}


@pytest.fixture
def paper():
    """One question written at the second try, and one that failed."""
    with span("paper", seed=7) as root:
        with span("question", number=1, **SLOT) as question:
            with pytest.raises(ValueError), span("attempt", number=1):
                raise ValueError("Two options are the same.")
            with span("attempt", number=2), span("llm", model="m", prompt_tokens=100, output_tokens=20, tokens_per_second=40.0) as call:
                call.detail["prompt"] = "Write"
        with pytest.raises(ValueError), span("question", number=2, **SLOT), span("attempt", number=1):
            raise ValueError("Cut off.")
    save_score(question.id, "faithfulness", 0.4, None, 2.0)
    save_score(question.id, "groundedness", None, "No verdict.", 2.0)
    return root.id


def test_overview(paper):
    data = report.overview()
    assert (data["totals"]["written"], data["totals"]["failed"], data["totals"]["first_try"]) == (1, 1, 0)
    assert data["totals"]["tokens"] == 120
    assert dict(data["rejections"]) == {"Two options are the same.": 1, "Cut off.": 1}
    assert data["quality"]["faithfulness"]["by_type"] == {"mcq": 0.4}
    assert (data["quality"]["groundedness"]["mean"], data["quality"]["groundedness"]["unscored"]) == (None, 1)
    assert [(m["use"], m["calls"]) for m in data["models"]] == [("writing", 1)]
    assert (data["runs"][0]["questions"], data["runs"][0]["failed"]) == (2, 1)
    json.dumps(data, allow_nan=False)


def test_overview_without_data_and_outside_the_period(paper):
    execute("UPDATE spans SET started = started - 3 * 86400")
    assert report.overview(days="1")["runs"] == []
    assert len(report.overview(days="7")["runs"]) == 1


def test_run_includes_the_prompts(paper):
    data = report.run(paper)
    assert next(s for s in data["spans"] if s["name"] == "llm")["detail"] == {"prompt": "Write"}
    assert len(data["scores"]) == 2
    with pytest.raises(LookupError):
        report.run("unknown")


def test_crashed_runs_are_closed(paper):
    execute("UPDATE spans SET status = 'running', seconds = NULL WHERE id = ?", (paper,))
    report.close_unfinished()
    assert report.overview()["runs"][0]["status"] == "stopped"


def test_sources_keep_their_order(monkeypatch):
    bank = [Question(id=id, type="mcq", marks=1, chapter="Electricity", subject="physics", question=f"Text of {id}",
                     options=(), source="Paper Q1") for id in ("q1", "q2", "q3")]
    monkeypatch.setattr(report, "load_bank", lambda: bank)
    assert [(q["id"], q["text"]) for q in report.sources("q3,q1")] == [("q3", "Text of q3"), ("q1", "Text of q1")]
    with pytest.raises(LookupError):
        report.sources("unknown")

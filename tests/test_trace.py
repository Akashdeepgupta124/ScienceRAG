import json

import pytest

from qbuilder import paths
from qbuilder.trace import execute, span


def rows():
    return {row["name"]: row for row in execute("SELECT * FROM spans")}


def test_spans_nest_and_share_a_run():
    with span("paper", seed=1) as paper:
        with span("question") as question:
            question.set(number=3)
            question.detail["answer"] = "5 Ω"
        with span("question 2"):
            pass
    saved = rows()
    assert saved["paper"]["parent"] is None
    assert saved["question"]["parent"] == saved["question 2"]["parent"] == paper.id
    assert {row["run"] for row in saved.values()} == {paper.id}
    assert json.loads(saved["question"]["attributes"]) == {"number": 3}
    assert json.loads(saved["question"]["detail"]) == {"answer": "5 Ω"}


def test_errors_are_recorded_and_raised():
    with pytest.raises(ValueError), span("attempt"):
        raise ValueError("Two options are the same.")
    assert (rows()["attempt"]["status"], rows()["attempt"]["error"]) == ("error", "Two options are the same.")


def test_closing_a_generator_counts_as_stopped():
    def work():
        with span("paper"):
            yield

    generator = work()
    next(generator)
    assert rows()["paper"]["status"] == "running"
    generator.close()
    assert rows()["paper"]["status"] == "stopped"


def test_work_goes_on_when_the_file_cannot_be_written(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "TRACES", tmp_path)  # a folder, not a file
    with span("paper"):
        result = "written"
    assert result == "written"

import numpy as np
import pytest

from qbuilder import search
from qbuilder.bank import Question


def question(id, text, type="short", chapter="Electricity"):
    return Question(id=id, type=type, marks=3, chapter=chapter, subject="physics", question=text, options=(), source="")


@pytest.fixture
def engine(monkeypatch, make_store):
    questions = [
        question("ohm", "State Ohm's law."),
        question("ohm_copy", "State Ohm's law again."),
        question("myopia", "Explain myopia.", chapter="Eye"),
        question("fuse", "Why is a fuse used ?", type="mcq"),
    ]
    vectors = np.array([[1, 0, 0], [0.99, 0.141, 0], [0, 1, 0], [0.6, 0, 0.8]], dtype=np.float32)
    monkeypatch.setattr(search, "embed_query", lambda text: np.array(
        [0, 1, 0] if "sight" in text else [1, 0, 0], dtype=np.float32))
    return search.QuestionSearch(questions, make_store(questions, vectors))


def ids(results):
    return [q.id for q in results]


def test_finds_meaning_without_shared_words(engine):
    assert ids(engine.search("short sight", k=1)) == ["myopia"]


def test_filters(engine):
    assert ids(engine.search("ohm", where=lambda q: q.type == "mcq")) == ["fuse"]
    assert ids(engine.search("ohm", where=lambda q: q.chapter == "Eye")) == ["myopia"]
    assert engine.search("ohm", where=lambda q: q.type == "case") == []


def test_fusion_rewards_agreement():
    scores = search.fuse(["a", "b"], ["b", "c"])
    assert max(scores, key=scores.get) == "b"


def test_diversity_skips_a_near_copy():
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    assert search.diversify({0: 1.0, 1: 0.9, 2: 0.85}, vectors, 2) == [0, 2]


def test_tokenize_matches_plurals_but_keeps_double_s():
    assert search.tokenize("The lens of Mirrors, glass") == ["len", "mirror", "glass"]

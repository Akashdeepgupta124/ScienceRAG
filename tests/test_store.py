import numpy as np
import pytest

from qbuilder import embeddings, store
from qbuilder.bank import Question

VECTORS = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)


def questions(*texts):
    return [Question(id=f"q{i}", type="mcq", marks=1, chapter="Electricity", subject="physics",
                     question=text, options=(), source="Paper Q1") for i, text in enumerate(texts)]


def test_nearest_is_ranked_by_cosine_similarity(make_store):
    saved = make_store(questions("a", "b", "c"), VECTORS)
    found = saved.nearest(VECTORS[0], k=3)
    assert [id for id, _ in found] == ["q0", "q1", "q2"]
    assert [similarity for _, similarity in found] == pytest.approx([1, 0.8, 0], abs=1e-5)
    assert [id for id, _ in saved.nearest(VECTORS[0], k=3, ids=["q2", "q1"])] == ["q1", "q2"]
    assert np.allclose(saved.vectors(), VECTORS)


def test_questions_are_embedded_again_only_when_they_change(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(store, "embed_documents", lambda texts: calls.append(texts) or VECTORS[:len(texts)])
    for texts in (["a", "b"], ["a", "b"], ["a", "new"]):
        saved = store.VectorStore(questions(*texts), tmp_path / "chroma")
    assert calls == [["a", "b"], ["a", "new"]]
    assert saved.collection.get("q1")["documents"] == ["new"]


def test_embeddings_have_unit_length(monkeypatch):
    monkeypatch.setattr(embeddings.ollama, "embed", lambda texts, model: [[3.0, 4.0]] * len(texts))
    assert np.allclose(embeddings.embed_documents(["a"]), [[0.6, 0.8]])

import pytest

from qbuilder import paths, store


@pytest.fixture(autouse=True)
def traces(tmp_path, monkeypatch):
    """Keep test spans out of the real trace file."""
    monkeypatch.setattr(paths, "TRACES", tmp_path / "traces.db")


@pytest.fixture
def make_store(tmp_path, monkeypatch):
    """Build a real ChromaDB in a temporary folder, with the given vectors as embeddings."""
    def make(questions, vectors):
        monkeypatch.setattr(store, "embed_documents", lambda texts: vectors)
        return store.VectorStore(questions, tmp_path / "chroma")

    return make

"""The vector database: ChromaDB, saved in data/chroma.

Each question is stored with its text, its details and its embedding. The
database is filled on first use, and again whenever the questions or the
embedding model change.
"""
import hashlib

import chromadb
import numpy as np
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from .embeddings import MODEL, embed_documents
from .paths import CHROMA
from .trace import span

NAME = "questions"


class VectorStore:
    def __init__(self, questions, path=CHROMA):
        self.ids = [q.id for q in questions]
        client = chromadb.PersistentClient(str(path), Settings(anonymized_telemetry=False))
        version = hashlib.sha256(repr((MODEL, questions)).encode()).hexdigest()
        self.collection = self._current(client, version) or self._fill(client, version, questions)

    def _current(self, client, version):
        """The saved collection, or None if it is missing, outdated or incomplete."""
        try:
            collection = client.get_collection(NAME, embedding_function=None)
        except NotFoundError:
            return None
        if collection.metadata.get("version") == version and collection.count() == len(self.ids):
            return collection
        client.delete_collection(NAME)

    def _fill(self, client, version, questions):
        texts = [q.text for q in questions]
        vectors = embed_documents(texts)
        collection = client.create_collection(
            NAME, embedding_function=None, metadata={"version": version},
            configuration={"hnsw": {"space": "cosine", "ef_search": 1000}})  # wide enough to be exact at this size
        collection.add(ids=self.ids, embeddings=vectors, documents=texts, metadatas=[
            {"type": q.type, "marks": q.marks, "chapter": q.chapter, "subject": q.subject, "source": q.source}
            for q in questions])
        return collection

    def nearest(self, vector, k, ids=None):
        """The k closest questions as (id, cosine similarity), best first. `ids` limits the choice."""
        with span("vector_search", k=k, pool=len(ids or self.ids)):
            found = self.collection.query(query_embeddings=[vector], n_results=k, ids=ids, include=["distances"])
        return [(id, 1 - distance) for id, distance in zip(found["ids"][0], found["distances"][0])]

    def vectors(self):
        """All embeddings, in the order of the questions."""
        saved = self.collection.get(include=["embeddings"])
        by_id = dict(zip(saved["ids"], saved["embeddings"]))
        return np.array([by_id[id] for id in self.ids], dtype=np.float32)

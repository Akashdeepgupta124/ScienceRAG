"""Turns text into unit vectors with the local embedding model."""
import numpy as np

from . import ollama

MODEL = "nomic-embed-text"
BATCH = 64


def _embed(texts, task):
    # nomic-embed-text is trained to expect a task prefix on every input.
    vectors = []
    for i in range(0, len(texts), BATCH):
        vectors += ollama.embed([f"{task}: {text}" for text in texts[i:i + BATCH]], MODEL)
    matrix = np.array(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def embed_query(text):
    return _embed([text], "search_query")[0]


def embed_documents(texts):
    return _embed(texts, "search_document")

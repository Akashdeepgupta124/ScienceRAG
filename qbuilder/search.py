"""Hybrid search over the question bank.

    python -m qbuilder.search "defects of the eye" --type short -k 5

1. Keyword search (BM25) finds exact terms such as "Fleming".
2. Embedding search (ChromaDB) finds the same idea in different words.
3. Weighted reciprocal rank fusion merges the two rankings.
4. Maximal marginal relevance drops results that repeat each other.
"""
import argparse
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .bank import load_bank
from .embeddings import embed_query
from .store import VectorStore
from .trace import span

RRF_K = 60               # standard fusion constant: damps the lead of the top ranks
SEMANTIC_WEIGHT = 2.0    # embeddings count double; equal weights let stray keywords win
CANDIDATES = 30          # results taken from each ranking, and kept after fusion
RELEVANCE_WEIGHT = 0.85  # 1.0 = relevance only, 0.0 = diversity only
STOPWORDS = frozenset("a an and are as at be by for from in into is it its of on or that the their this to "
                      "was what when which why how with following given name state write".split())


def tokenize(text):
    """Lower-case words without stopwords or a plural "s"."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [re.sub(r"(?<=[a-z]{3})(?<!s)s$", "", w) for w in words if w not in STOPWORDS]


def fuse(keyword, semantic):
    """Weighted reciprocal rank fusion: {item: score} from two best-first rankings."""
    scores = {}
    for weight, ranking in ((1.0, keyword), (SEMANTIC_WEIGHT, semantic)):
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + weight / (RRF_K + rank)
    return scores


def diversify(scores, vectors, k):
    """Maximal marginal relevance: pick k items that score well but differ from each other."""
    remaining = sorted(scores, key=scores.get, reverse=True)
    top_score = scores[remaining[0]]
    picked = []

    def value(item):
        overlap = max((float(vectors[item] @ vectors[p]) for p in picked), default=0.0)
        return RELEVANCE_WEIGHT * scores[item] / top_score - (1 - RELEVANCE_WEIGHT) * overlap

    while remaining and len(picked) < k:
        best = max(remaining, key=value)
        remaining.remove(best)
        picked.append(best)
    return picked


class QuestionSearch:
    def __init__(self, questions, store):
        self.questions = questions
        self.store = store
        self.vectors = store.vectors()
        self.position = {q.id: i for i, q in enumerate(questions)}
        self.bm25 = BM25Okapi([tokenize(q.text) for q in questions])

    @classmethod
    def from_bank(cls):
        questions = load_bank()
        return cls(questions, VectorStore(questions))

    def similarity(self, a, b):
        """Cosine similarity of two questions in the bank."""
        return float(self.vectors[self.position[a.id]] @ self.vectors[self.position[b.id]])

    def keyword_ranking(self, query, pool):
        scores = self.bm25.get_scores(tokenize(query))
        return sorted((i for i in pool if scores[i] > 0), key=lambda i: -scores[i])

    def semantic_ranking(self, query, pool):
        nearest = self.store.nearest(embed_query(query), CANDIDATES, [self.questions[i].id for i in pool])
        return [self.position[id] for id, _ in nearest]

    def search(self, query, k=5, where=lambda question: True):
        """Return the k best questions among those accepted by `where`."""
        pool = [i for i, q in enumerate(self.questions) if where(q)]
        if not pool:
            return []
        with span("search", pool=len(pool), k=k) as s:
            keyword = self.keyword_ranking(query, pool)[:CANDIDATES]
            semantic = self.semantic_ranking(query, pool)
            fused = fuse(keyword, semantic)
            best = dict(sorted(fused.items(), key=lambda item: -item[1])[:CANDIDATES])
            picked = diversify(best, self.vectors, k)
            s.set(results=[{"id": self.questions[i].id, "fused": round(fused[i], 4),
                            "keyword_rank": keyword.index(i) + 1 if i in keyword else None,
                            "semantic_rank": semantic.index(i) + 1 if i in semantic else None} for i in picked])
            return [self.questions[i] for i in picked]


def main():
    parser = argparse.ArgumentParser(description="Search the question bank.")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5, help="number of results")
    parser.add_argument("--type", help="mcq, assertion_reason, very_short, short, long or case")
    parser.add_argument("--chapter", help="exact chapter name")
    args = parser.parse_args()

    results = QuestionSearch.from_bank().search(
        args.query, args.k,
        where=lambda q: args.type in (None, q.type) and args.chapter in (None, q.chapter))
    for rank, q in enumerate(results, 1):
        print(f"\n{rank}. [{q.id} | {q.type} | {q.marks}m | {q.chapter}]\n{q.text}")
    if not results:
        print("No matching questions.")


if __name__ == "__main__":
    main()

import random

import numpy as np
import pytest

from qbuilder import search
from qbuilder.bank import Question
from qbuilder.plan import Slot
from qbuilder.retrieve import retrieve

SLOT = Slot(number=10, type="case", marks=4, chapter="Heredity", subject="biology")


@pytest.fixture
def engine(monkeypatch, make_store):
    def questions(kind, chapter, count):
        return [Question(id=f"{kind}-{chapter}-{n}", type=kind, marks=1, chapter=chapter, subject="",
                         question=f"{chapter} idea {n}\nOR\nunrelated", options=(), source="") for n in range(count)]

    bank = [*questions("case", "Heredity", 1), *questions("case", "Light", 5),
            *questions("short", "Heredity", 6), *questions("short", "Light", 6)]
    vectors = np.eye(len(bank), dtype=np.float32)
    monkeypatch.setattr(search, "embed_query", lambda text: vectors[0])
    return search.QuestionSearch(bank, make_store(bank, vectors))


def test_style_borrows_from_other_chapters_when_short(engine):
    style = retrieve(SLOT, engine, random.Random(0)).style
    assert [q.chapter for q in style] == ["Heredity", "Light", "Light"]
    assert {q.type for q in style} == {"case"} and len(set(style)) == 3


def test_topic_stays_in_chapter_and_uses_other_types(engine):
    topic = retrieve(SLOT, engine, random.Random(0)).topic
    assert len(topic) == 4 and {(q.type, q.chapter) for q in topic} == {("short", "Heredity")}


def test_searches_only_the_first_alternative(engine, monkeypatch):
    queries = []
    monkeypatch.setattr(search, "embed_query", lambda text: queries.append(text) or engine.vectors[0])
    retrieve(SLOT, engine, random.Random(0))
    assert set(queries) == {"Heredity idea 0"}

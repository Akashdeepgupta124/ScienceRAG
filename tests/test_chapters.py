import pytest

from qbuilder.chapters import CHAPTERS, DECISIVE, chapter_of


@pytest.mark.parametrize("text, chapter", [
    ("The maintenance functions of living organisms go on. Write the chemical equation.", "Life Processes"),
    ("In bifocal lenses used for the correction of presbyopia :", "The Human Eye and the Colourful World"),
    ("State Ohm's law. How is an ammeter connected ?", "Electricity"),
    ("Pyruvate is converted into lactic acid in :", "Life Processes"),
    ("Mendel crossed a round seeded plant with a wrinkled one. Describe pollination and the seed.", "Heredity"),
    ("List two features of Mendeleev's Periodic Table.", "Periodic Classification (old syllabus)"),
    ("Hello", None),
])
def test_chapter_of(text, chapter):
    assert chapter_of(text)[0] == chapter


def test_decisive_chapters_exist():
    assert {name for _, name in DECISIVE} <= set(CHAPTERS)

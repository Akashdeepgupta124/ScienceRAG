"""The question bank: cleaned questions that are safe to learn from."""
import json
from dataclasses import dataclass

from .chapters import in_current_syllabus
from .paths import QUESTIONS


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    marks: int
    chapter: str
    subject: str
    question: str
    options: tuple[str, ...]
    source: str

    @property
    def text(self):
        """Question and options as one string, used for search."""
        return "\n".join([self.question, *self.options])


def load_bank(path=QUESTIONS):
    """Load the clean questions that belong to the current syllabus."""
    with open(path, encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    return [
        Question(id=r["id"], type=r["type"], marks=r["marks"], chapter=r["chapter"], subject=r["subject"],
                 question=r["question"], options=tuple(r["options"] or ()), source=f"{r['paper']} Q{r['number']}")
        for r in records
        if r["status"] == "clean" and in_current_syllabus(r["chapter"])
    ]

"""Write a new question, with its answer, from the retrieved past questions.

The model writes the content. The code keeps control of everything that must
be exact: the marks of each part, the option order and the answer letter.
"""
import json
import re
from dataclasses import dataclass

from . import ollama
from .plan import Slot
from .trace import span

MODEL = "qwen3:4b"
ATTEMPTS = 3

TEXT = {"type": "string", "minLength": 1}

# The model arguing with itself, a sure sign of a faulty question.
SELF_DOUBT = re.compile(
    r"\b(?:wait,|however, the question|contradicts|re-?check|double-check|let me|let's|(?:a|the|my) mistake)", re.I)

# Marks of each part, for the types that are answered in writing.
PART_MARKS = {"very_short": (1, 1), "short": (1, 2), "long": (1, 2, 2), "case": (1, 1, 2)}

AR_OPTIONS = (
    "Both Assertion (A) and Reason (R) are true and Reason (R) is the correct explanation of Assertion (A).",
    "Both Assertion (A) and Reason (R) are true, but Reason (R) is not the correct explanation of Assertion (A).",
    "Assertion (A) is true, but Reason (R) is false.",
    "Assertion (A) is false, but Reason (R) is true.",
)

SYSTEM = """You set CBSE Class 10 Science board papers. You write one new question at a time.
Rules:
- Test the same idea as the past questions, but with a new situation, example or numbers. Never copy them.
- Use only facts from the NCERT Class 10 Science textbook. Be scientifically correct.
- The question must be complete in words: no figure, graph or table, and do not ask for a drawing.
- Write formulas in plain text, such as H2SO4, and give units with every number.
- Work out each answer step by step in as few words as possible. Never comment on your own work."""

INSTRUCTIONS = {
    "mcq": "Write one multiple choice question. Solve it in `solution`, then give the `correct` option "
           "and three `wrong` options. The wrong options must be plausible but clearly false.",
    "assertion_reason": "Write an `assertion` and a `reason`, each one a plain statement. In `solution`, judge each "
                        "statement, then say whether the reason explains the assertion. At least one must be true.",
    "case": "Write a `stem`: a passage of 60 to 100 words about a real-life situation, with no questions in it. "
            "Then write the parts, which must be answered using the passage and the chapter.",
}
WRITTEN = "Write a one-sentence `stem` that introduces the situation, with no questions in it. Then write the parts."


@dataclass(frozen=True)
class Part:
    question: str
    marks: int
    working: str
    answer: str


@dataclass(frozen=True)
class Draft:
    """A generated question. Objective types use options and answer; written types use parts."""
    slot: Slot
    sources: tuple[str, ...]
    stem: str
    options: tuple[str, ...] = ()
    answer: str = ""
    solution: str = ""
    parts: tuple[Part, ...] = ()


def obj(**properties):
    """JSON schema of an object whose fields are all required, written in this order."""
    return {"type": "object", "properties": properties, "required": list(properties)}


def array(items, count):
    return {"type": "array", "items": items, "minItems": count, "maxItems": count}


def schema_for(kind):
    """The solution always comes before the verdict, so the model reasons first."""
    if kind == "mcq":
        return obj(question=TEXT, solution=TEXT, correct=TEXT, wrong=array(TEXT, 3))
    if kind == "assertion_reason":
        true_or_false = {"type": "boolean"}
        return obj(assertion=TEXT, reason=TEXT, solution=TEXT,
                   assertion_true=true_or_false, reason_true=true_or_false, reason_explains=true_or_false)
    part = obj(question=TEXT, working=TEXT, answer=TEXT)
    return obj(stem=TEXT, parts=array(part, len(PART_MARKS[kind])))


def build_prompt(context):
    slot = context.slot
    instructions = INSTRUCTIONS.get(slot.type, WRITTEN)
    if slot.type in PART_MARKS:
        marks = ", ".join(f"part {i}: {m} mark{'s' * (m > 1)}" for i, m in enumerate(PART_MARKS[slot.type], 1))
        instructions += (f" Marks are {marks}. For each part, reason or calculate in `working`, then give the "
                         "model `answer` a student should write, with one point for each mark.")

    def examples(questions):
        return "\n\n".join(f"<example>\n{q.text}\n</example>" for q in questions)

    return "\n\n".join([
        f"Chapter: {slot.chapter}",
        f"Past questions of this type. Follow their style and difficulty:\n{examples(context.style)}",
        f"Other past questions on this topic, for content:\n{examples(context.topic)}",
        instructions,
    ])


def build_draft(context, reply, rng):
    """Turn the model's reply into a Draft. Raises ValueError if it is unusable."""
    if SELF_DOUBT.search(json.dumps(reply, ensure_ascii=False)):
        raise ValueError("The model doubted its own question.")
    slot = context.slot
    sources = tuple(q.id for q in context.style + context.topic)
    if slot.type == "mcq":
        options = [reply["correct"], *reply["wrong"]]
        if len({option.strip().lower() for option in options}) < 4:
            raise ValueError("Two options are the same.")
        rng.shuffle(options)
        return Draft(slot, sources, reply["question"], tuple(options),
                     "ABCD"[options.index(reply["correct"])], reply["solution"])
    if slot.type == "assertion_reason":
        verdict = (reply["assertion_true"], reply["reason_true"])
        if verdict == (False, False):
            raise ValueError("Both statements are false, which no option covers.")
        both_true = "A" if reply["reason_explains"] else "B"
        answer = {(True, True): both_true, (True, False): "C", (False, True): "D"}[verdict]
        stem = f"Assertion (A) : {reply['assertion']}\nReason (R) : {reply['reason']}"
        return Draft(slot, sources, stem, AR_OPTIONS, answer, reply["solution"])
    parts = tuple(Part(p["question"], marks, p["working"], p["answer"])
                  for p, marks in zip(reply["parts"], PART_MARKS[slot.type]))
    return Draft(slot, sources, reply["stem"], parts=parts)


def generate(context, rng):
    """Write one question, trying again if the reply is unusable."""
    prompt, schema = build_prompt(context), schema_for(context.slot.type)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with span("attempt", number=attempt):
                reply = ollama.chat_json(SYSTEM, prompt, schema, MODEL, seed=rng.randrange(2**31))
                return build_draft(context, reply, rng)
        except ValueError:
            if attempt == ATTEMPTS:
                raise


def question_text(draft):
    """The question as a student sees it."""
    lines = [draft.stem, *(f"({letter}) {option}" for letter, option in zip("ABCD", draft.options)),
             *(f"({letter}) {part.question} [{part.marks}]" for letter, part in zip("abc", draft.parts))]
    return "\n".join(lines)


def answer_text(draft):
    """The answer key."""
    if draft.parts:
        return "\n".join(f"({letter}) {part.answer}" for letter, part in zip("abc", draft.parts))
    return f"({draft.answer}) {draft.options['ABCD'.index(draft.answer)]}\n{draft.solution}"


def render(draft):
    """Question and answer as plain text."""
    slot = draft.slot
    return (f"Q{slot.number}. [{slot.marks}m, {slot.type}, {slot.chapter}]\n{question_text(draft)}\n"
            f"Answer:\n{answer_text(draft)}")

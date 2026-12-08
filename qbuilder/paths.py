"""Where the project keeps its files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_PAPERS = ROOT / "output_english"
DATA = ROOT / "data"
QUESTIONS = DATA / "questions.jsonl"
CHROMA = DATA / "chroma"
TRACES = DATA / "traces.db"

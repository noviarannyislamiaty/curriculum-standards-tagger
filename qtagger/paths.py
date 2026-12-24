"""Project-relative paths (work from any extracted copy)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
STANDARDS_PATH = DATA_DIR / "standards.json"
QUESTIONS_PATH = DATA_DIR / "questions.csv"
MODEL_PATH = MODEL_DIR / "tagger.pkl"

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qtagger.evaluate import split  # noqa: E402
from qtagger.pipeline import QuestionTagger  # noqa: E402
from qtagger.standards import Framework  # noqa: E402

DATA = ROOT / "data"


@pytest.fixture(scope="session")
def framework():
    return Framework.load(DATA / "standards.json")


@pytest.fixture(scope="session")
def bank():
    return pd.read_csv(DATA / "questions.csv")


@pytest.fixture(scope="session")
def train_test(bank):
    return split(bank, seed=7)


@pytest.fixture(scope="session")
def tagger(framework, train_test):
    train, _ = train_test
    return QuestionTagger(framework).fit(train)

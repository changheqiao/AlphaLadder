from pathlib import Path

import pytest

from qrbase import pipeline
from qrbase.cv import Evaluator
from qrbase.fixture import create_fixture
from qrbase.model import FixedModel


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    root = tmp_path_factory.mktemp("qr")
    data = pipeline.load_data("dev", root=create_fixture(root / "fixture"), verify=True)
    return Evaluator(data, FixedModel(), Path(root / "cache"))

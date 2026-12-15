from pathlib import Path

import pytest
import torch

from redmall.data import Catalog, read_rows
from redmall.model import Config, RedMall

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(1)
    torch.manual_seed(7)


@pytest.fixture
def catalog():
    return Catalog(read_rows(EXAMPLES / "catalog.jsonl"))


@pytest.fixture
def model(catalog):
    return RedMall(Config(catalog.sizes, width=16, blocks=1))

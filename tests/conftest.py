import os
import shutil
from pathlib import Path

import pytest

os.environ["EMBEDDER"] = "hash"  # tests need no model download

from jobmatch import config  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample_jobs.csv"


@pytest.fixture()
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setattr(config, "EMBEDDER", "hash")
    monkeypatch.setattr(config, "RERANK", False)
    return tmp_path


@pytest.fixture()
def loaded(fresh_db):
    from jobmatch.ingest import ingest_csv
    from jobmatch.retrieval import Index
    ingest_csv(str(SAMPLE))
    return Index()

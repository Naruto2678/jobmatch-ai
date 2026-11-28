import csv

import pytest

from jobmatch.db import db
from jobmatch.ingest import ingest_csv
from tests.conftest import SAMPLE


def count():
    with db() as c:
        return c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], c.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]


def test_ingest_and_idempotent(fresh_db):
    s1 = ingest_csv(str(SAMPLE))
    jobs, vecs = count()
    assert s1["new"] == jobs == vecs > 100
    s2 = ingest_csv(str(SAMPLE))
    assert s2["new"] == 0 and s2["duplicates"] == s2["read"] - s2["invalid"]
    assert count() == (jobs, vecs)


def test_incremental_only_embeds_new_rows(fresh_db, tmp_path):
    ingest_csv(str(SAMPLE), limit=50)
    before = count()[0]
    stats = ingest_csv(str(SAMPLE))
    assert stats["new"] == count()[0] - before and stats["duplicates"] > 0


def test_header_aliases_and_invalid_rows(fresh_db, tmp_path):
    p = tmp_path / "kaggle.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Job Title", "Company Name", "Job Location", "Job Description"])
        w.writerow(["Rust Developer", "Acme", "Pune", "<p>Write <b>Rust</b> services</p>"])
        w.writerow(["", "Acme", "Pune", "no title -> invalid"])
        w.writerow(["No description", "Acme", "Pune", ""])
    s = ingest_csv(str(p))
    assert (s["new"], s["invalid"]) == (1, 2)
    with db() as c:
        assert c.execute("SELECT description FROM jobs").fetchone()[0] == "Write Rust services"


def test_missing_title_column_raises(fresh_db, tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("foo,bar\n1,2\n")
    with pytest.raises(ValueError, match="title"):
        ingest_csv(str(p))


def test_embedder_mismatch_is_refused(fresh_db):
    from jobmatch.embeddings import HashEmbedder
    ingest_csv(str(SAMPLE), limit=10)
    other = HashEmbedder()
    other.name = "different-model"
    with pytest.raises(ValueError, match="embedder"):
        ingest_csv(str(SAMPLE), embedder=other)

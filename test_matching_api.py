import io

import pytest
from fastapi.testclient import TestClient

from jobmatch import api, config
from jobmatch.matching import JobFit, MatchReport, ResumeProfile, match_resume
from tests.conftest import SAMPLE
from tests.fakes import FakeLLM


def make_pdf(text):
    from pypdf import PdfWriter
    # minimal text PDF built by hand (no extra deps)
    content = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    return out


def test_resume_match_drops_hallucinations(loaded):
    real = loaded.search("python backend", "hybrid", 3)[0]["job_id"]
    profile = ResumeProfile(target_roles=["Backend Engineer"], skills=["Python", "SQL"], summary="s")
    report = MatchReport(fits=[
        JobFit(job_id=real, fit_score=80, matched_skills=["Python", "Kubernetes"], missing_skills=["Redis"], reason="ok"),
        JobFit(job_id="made-up-id", fit_score=99, reason="hallucinated")])
    out = match_resume(FakeLLM(structured=[profile, report]), loaded, make_pdf("Python developer resume"), k=5)
    assert [f["job_id"] for f in out["fits"]] == [real]
    assert out["fits"][0]["matched_skills"] == ["Python"]  # 'Kubernetes' not in resume -> removed
    assert out["dropped"] == {"ungrounded_job_ids": 1, "ungrounded_skills": 1}


def test_pdf_without_text_is_rejected(loaded):
    with pytest.raises(ValueError):
        match_resume(FakeLLM(), loaded, b"%PDF-1.4 not really a pdf")


@pytest.fixture()
def client(fresh_db, monkeypatch):
    api.get_index.cache_clear()
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    with TestClient(api.app) as c:
        yield c
    api.get_index.cache_clear()


def test_api_flow(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/evals").status_code == 405 and client.get("/evals").status_code == 409  # empty index
    with open(SAMPLE, "rb") as f:
        r = client.post("/ingest", files={"file": ("jobs.csv", f, "text/csv")})
    assert r.status_code == 200 and r.json()["new"] > 100
    with open(SAMPLE, "rb") as f:
        assert client.post("/ingest", files={"file": ("jobs.csv", f, "text/csv")}).json()["new"] == 0
    s = client.post("/search", json={"query": "machine learning engineer", "k": 5}).json()
    assert s["count"] == 5
    assert client.post("/search", json={"query": "x"}).status_code == 422
    assert client.post("/search", json={"query": "python", "mode": "bogus"}).status_code == 422
    assert client.get("/stats").json()["jobs"] > 100
    assert "hybrid" in client.get("/evals").json()["summary"]
    assert client.get("/").status_code == 200


def test_llm_endpoints_need_key(client):
    assert client.post("/chat", json={"message": "hi"}).status_code == 503
    assert client.post("/resume/match", files={"file": ("r.pdf", b"x", "application/pdf")}).status_code == 503


def test_bad_csv_upload(client):
    r = client.post("/ingest", files={"file": ("bad.csv", b"foo,bar\n1,2\n", "text/csv")})
    assert r.status_code == 422

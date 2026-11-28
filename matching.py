"""Resume -> structured profile -> retrieval -> grounded per-job fit report."""
import io
import json

from pydantic import BaseModel, Field


class ResumeProfile(BaseModel):
    name: str | None = None
    target_roles: list[str] = Field(default_factory=list, description="Job titles this person fits")
    skills: list[str] = Field(default_factory=list)
    years_experience: float = 0
    education: str | None = None
    summary: str = ""


class JobFit(BaseModel):
    job_id: str
    fit_score: int = Field(ge=0, le=100)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    reason: str


class MatchReport(BaseModel):
    fits: list[JobFit]


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader
    try:
        text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages).strip()
    except Exception as e:
        raise ValueError(f"Could not read this PDF ({type(e).__name__})") from e
    if not text:
        raise ValueError("No text could be extracted from this PDF (is it a scanned image?)")
    return text


def match_resume(llm, index, pdf_bytes, k=8):
    text = pdf_to_text(pdf_bytes)[:8000]
    profile = llm.generate_structured(
        "Extract a structured profile from this resume. Only use facts stated in the resume.\n\nRESUME:\n" + text, ResumeProfile)
    query = " ".join(profile.target_roles[:3] + profile.skills[:12]).strip() or profile.summary
    results = index.search(query, "hybrid", k)
    if not results:
        return {"profile": profile.model_dump(), "query": query, "results": [], "fits": [], "dropped": {}}
    jobs = [{k_: r[k_] for k_ in ("job_id", "title", "company", "location", "skills", "snippet")} for r in results]
    report = llm.generate_structured(
        "Score how well this candidate fits each job (0-100). Use ONLY the profile and job data below. "
        "matched_skills must come from the candidate's skills; missing_skills from the job's skills. "
        "Lower the score by 20-40 points for Senior, Lead or Principal roles when the candidate has little "
        f"experience (candidate years_experience: {profile.years_experience}), and state the seniority gap in the reason. "
        "Return one entry per job_id.\n\nPROFILE:\n" + profile.model_dump_json() + "\n\nJOBS:\n" + json.dumps(jobs), MatchReport)
    # Groundedness checks: drop fits for jobs we never retrieved, and skills the candidate doesn't list.
    valid_ids, have = {r["job_id"] for r in results}, {s.lower() for s in profile.skills}
    fits, seen, bad_ids, bad_skills = [], set(), 0, 0
    for f in report.fits:
        if f.job_id not in valid_ids or f.job_id in seen:
            bad_ids += 1
            continue
        seen.add(f.job_id)
        kept = [s for s in f.matched_skills if s.lower() in have or any(s.lower() in h for h in have)]
        bad_skills += len(f.matched_skills) - len(kept)
        f.matched_skills = kept
        fits.append(f)
    fits.sort(key=lambda f: -f.fit_score)
    return {"profile": profile.model_dump(), "query": query, "results": results,
            "fits": [f.model_dump() for f in fits],
            "dropped": {"ungrounded_job_ids": bad_ids, "ungrounded_skills": bad_skills}}

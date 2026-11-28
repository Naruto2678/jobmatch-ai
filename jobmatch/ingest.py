"""CSV -> SQLite ingestion. Incremental: a job already in the DB is never re-embedded,
so re-running on a changing file only pays for the NEW postings.

Usage: python -m jobmatch.ingest path/to/jobs.csv [--limit 5000]"""
import argparse
import csv
import hashlib
import re

from .db import db, get_meta, set_meta
from .embeddings import get_embedder

ALIASES = {
    "title": ["title", "job_title", "jobtitle", "position", "role"],
    "company": ["company", "company_name", "employer", "organization"],
    "location": ["location", "job_location", "city"],
    "work_type": ["work_type", "formatted_work_type", "job_type", "employment_type", "type"],
    "description": ["description", "job_description", "jobdescription", "details"],
    "skills": ["skills", "job_skills", "skills_desc", "skill_set", "key_skills"],
    "url": ["url", "job_posting_url", "job_link", "link", "apply_url"],
    "posted_at": ["posted_at", "listed_time", "date_posted", "posted", "original_listed_time"],
    "ext_id": ["job_id", "posting_id", "id"],
    "remote": ["remote_allowed", "remote"],
    "level": ["level", "seniority_level", "experience_level"],
}


def clean(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def doc_text(r):
    """The text that gets embedded and BM25-indexed for one job."""
    parts = [r["title"], r["company"], r["location"], r["work_type"],
             f"Skills: {r['skills']}" if r["skills"] else "", (r["description"] or "")[:1500]]
    return ". ".join(p for p in parts if p)


def make_id(title, company, location):
    return hashlib.sha1(f"{title}|{company}|{location}".lower().encode()).hexdigest()[:16]


def header_map(fieldnames):
    """Map our canonical column names to whatever the CSV calls them."""
    norm = {re.sub(r"[\s\-]+", "_", f.strip().lower()): f for f in fieldnames}
    out = {}
    for canon, names in ALIASES.items():
        for a in names:
            if a in norm:
                out[canon] = norm[a]
                break
    return out


def normalize(row, hmap):
    rec = {k: clean(row.get(hmap[k], "")) if k in hmap else "" for k in ALIASES}
    if not rec["title"] or not (rec["description"] or rec["skills"]):
        return None
    if rec["remote"].lower() in ("true", "yes", "1"):  # make "remote" filterable via the location text
        rec["location"] = f"{rec['location']} (Remote)" if rec["location"] else "Remote"
    if rec["level"]:  # e.g. "Full-time · Entry level", so work_type filters can match seniority too
        rec["work_type"] = " · ".join(x for x in (rec["work_type"], rec["level"]) if x)
    # prefer the dataset's own job id; otherwise hash title+company+location
    rec["id"] = rec["ext_id"] or make_id(rec["title"], rec["company"], rec["location"])
    return rec


def _flush(conn, pending, embedder):
    vecs = embedder.encode([doc_text(r) for r in pending])
    conn.executemany(
        "INSERT OR IGNORE INTO jobs(id,title,company,location,work_type,description,skills,url,posted_at) VALUES(?,?,?,?,?,?,?,?,?)",
        [(r["id"], r["title"], r["company"], r["location"], r["work_type"], r["description"],
          r["skills"], r["url"], r["posted_at"]) for r in pending])
    conn.executemany("INSERT OR REPLACE INTO embeddings(job_id,vec) VALUES(?,?)",
                     [(r["id"], vecs[i].tobytes()) for i, r in enumerate(pending)])


def ingest_csv(path, limit=None, batch_size=256, embedder=None):
    embedder = embedder or get_embedder()
    csv.field_size_limit(10**7)
    stats = {"read": 0, "new": 0, "duplicates": 0, "invalid": 0}
    with db() as conn:
        stored = get_meta(conn, "embedder")
        if stored and stored != embedder.name:
            raise ValueError(f"DB was built with embedder '{stored}' but current is '{embedder.name}'. "
                             "Delete the DB file (or set EMBEDDER back) and re-ingest.")
        set_meta(conn, "embedder", embedder.name)
        seen = {r[0] for r in conn.execute("SELECT id FROM jobs")}
        pending = []
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError("CSV has no header row")
            hmap = header_map(reader.fieldnames)
            if "title" not in hmap:
                raise ValueError(f"No title column found. Columns: {reader.fieldnames}")
            for row in reader:
                if limit and stats["read"] >= limit:
                    break
                stats["read"] += 1
                rec = normalize(row, hmap)
                if rec is None:
                    stats["invalid"] += 1
                elif rec["id"] in seen:
                    stats["duplicates"] += 1
                else:
                    seen.add(rec["id"])
                    pending.append(rec)
                    if len(pending) >= batch_size:
                        _flush(conn, pending, embedder)
                        stats["new"] += len(pending)
                        pending = []
        if pending:
            _flush(conn, pending, embedder)
            stats["new"] += len(pending)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    print(ingest_csv(a.csv_path, a.limit))

import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config
from .agent import JobAgent
from .evals import run_eval
from .ingest import ingest_csv
from .matching import match_resume
from .retrieval import Index

STATIC = Path(__file__).parent / "static"


@lru_cache(maxsize=1)
def get_index():
    return Index()


@lru_cache(maxsize=1)
def get_llm():
    from .llm import GeminiClient
    return GeminiClient()


def require_llm():
    if not config.GEMINI_API_KEY:
        raise HTTPException(503, "GEMINI_API_KEY is not set. Chat and resume matching need it; search/evals do not.")
    return get_llm()


@asynccontextmanager
async def lifespan(app):
    if config.AUTO_INGEST_CSV and Path(config.AUTO_INGEST_CSV).exists() and get_index().size() == 0:
        ingest_csv(config.AUTO_INGEST_CSV)
    yield


app = FastAPI(title="JobMatch AI", lifespan=lifespan)


class SearchReq(BaseModel):
    query: str = Field(min_length=2)
    mode: str = Field("hybrid", pattern="^(keyword|semantic|hybrid)$")
    k: int = Field(10, ge=1, le=50)
    location: str | None = None
    work_type: str | None = None
    rerank: bool | None = None


class ChatReq(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


async def read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {config.MAX_UPLOAD_MB} MB")
    return data


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    from .embeddings import get_embedder
    return {"jobs": get_index().size(), "embedder": get_embedder().name, "rerank": config.RERANK,
            "llm_configured": bool(config.GEMINI_API_KEY), "llm_model": config.GEMINI_MODEL}


@app.post("/search")
def search(req: SearchReq):
    try:
        res = get_index().search(req.query, req.mode, req.k, {"location": req.location, "work_type": req.work_type}, req.rerank)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {"mode": req.mode, "count": len(res), "results": res}


@app.post("/chat")
def chat(req: ChatReq):
    llm = require_llm()
    sid = req.session_id or uuid.uuid4().hex[:12]
    try:
        out = JobAgent(llm, get_index()).chat(sid, req.message)
    except Exception as e:
        raise HTTPException(502, f"LLM call failed: {type(e).__name__}: {e}")
    return {"session_id": sid, **out}


@app.post("/resume/match")
async def resume_match(file: UploadFile = File(...), k: int = 8):
    llm = require_llm()
    data = await read_upload(file)
    try:
        return match_resume(llm, get_index(), data, max(1, min(k, 15)))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(502, f"LLM call failed: {type(e).__name__}: {e}")


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    data = await read_upload(file)
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(data)
    try:
        stats_ = ingest_csv(tmp.name)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(tmp.name)
    return {**stats_, "total_jobs": get_index().size()}


@app.get("/evals")
def evals(k: int = 10):
    if get_index().size() == 0:
        raise HTTPException(409, "No jobs ingested yet")
    return run_eval(get_index(), k=k)


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")

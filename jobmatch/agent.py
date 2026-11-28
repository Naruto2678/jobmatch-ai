"""Tool-calling job-search agent with per-session memory stored in SQLite."""
import json

from pydantic import BaseModel, Field, ValidationError

from . import config
from .db import db

SYSTEM = (
    "You are JobMatch, a job-search assistant. You can ONLY recommend jobs returned by your tools; never invent "
    "jobs, companies or details. State only facts present in the tool results: do not add details such as "
    "on-site/hybrid, salary or benefits unless they appear there. Use search_jobs to find jobs (call it again with "
    "refined filters when the user narrows the request, e.g. 'only remote'). Use get_job_details before discussing "
    "a job in depth. If a search returns nothing, say so and suggest how to broaden it. Keep answers concise and "
    "cite job_id for each job you mention.")

TOOLS = [
    {"name": "search_jobs",
     "description": "Search the jobs index with a natural-language query. Optional filters narrow results.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "What the user is looking for, in natural language"},
         "location": {"type": "string", "description": "City or 'remote' (optional)"},
         "work_type": {"type": "string", "description": "e.g. internship, full-time, contract (optional)"},
         "k": {"type": "integer", "description": "How many results, 1-10 (default 5)"}}, "required": ["query"]}},
    {"name": "get_job_details",
     "description": "Get the full description of one job by its job_id.",
     "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}},
]


class SearchArgs(BaseModel):
    query: str = Field(min_length=2)
    location: str | None = None
    work_type: str | None = None
    k: int = Field(5, ge=1, le=10)


class DetailArgs(BaseModel):
    job_id: str = Field(min_length=4)


class SessionStore:
    def load(self, session_id, limit=40):
        with db() as conn:
            rows = conn.execute("SELECT payload FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
                                (session_id, limit)).fetchall()
        msgs = [json.loads(r["payload"]) for r in reversed(rows)]
        while msgs and msgs[0]["role"] != "user":  # never start history mid tool-exchange
            msgs.pop(0)
        return msgs

    def append(self, session_id, msgs):
        with db() as conn:
            conn.executemany("INSERT INTO messages(session_id,payload) VALUES(?,?)",
                             [(session_id, json.dumps(m)) for m in msgs])


class JobAgent:
    def __init__(self, llm, index, store=None):
        self.llm, self.index, self.store = llm, index, store or SessionStore()

    def _run_tool(self, name, args):
        try:
            if name == "search_jobs":
                a = SearchArgs(**args)
                filters = {"location": a.location, "work_type": a.work_type}
                hits = self.index.search(a.query, "hybrid", a.k, filters)
                return {"count": len(hits), "results": [{k: h[k] for k in ("job_id", "title", "company", "location", "work_type", "skills", "snippet")} for h in hits]}
            if name == "get_job_details":
                a = DetailArgs(**args)
                job = self.index.get(a.job_id)
                return {k: job[k] for k in ("id", "title", "company", "location", "work_type", "skills", "description", "url")} if job else {"error": f"No job with id {a.job_id}"}
            return {"error": f"Unknown tool {name}"}
        except ValidationError as e:  # bad tool args from the model: tell it, let it retry
            return {"error": f"Invalid arguments: {e.errors()[0]['msg']} ({e.errors()[0]['loc']})"}
        except Exception as e:
            return {"error": f"Tool failed: {type(e).__name__}"}

    def chat(self, session_id, message):
        user = {"role": "user", "content": message}
        msgs, new, trace = self.store.load(session_id) + [user], [user], []
        for _ in range(config.MAX_TOOL_STEPS):
            turn = self.llm.generate(msgs, TOOLS, SYSTEM)
            if not turn.tool_calls:
                final = {"role": "assistant", "content": turn.text or "Sorry, I couldn't produce an answer."}
                new.append(final)
                self.store.append(session_id, new)
                return {"answer": final["content"], "tool_trace": trace, "steps": len(trace)}
            asst = {"role": "assistant", "content": turn.text,
                    "tool_calls": [{"name": c.name, "args": c.args, "sig": c.signature} for c in turn.tool_calls]}
            msgs.append(asst)
            new.append(asst)
            for c in turn.tool_calls:
                result = self._run_tool(c.name, c.args)
                trace.append({"tool": c.name, "args": c.args, "ok": "error" not in result,
                              "results": result.get("count") if "count" in result else None, "error": result.get("error")})
                tm = {"role": "tool", "name": c.name, "content": json.dumps(result)}
                msgs.append(tm)
                new.append(tm)
        final = {"role": "assistant", "content": "I hit my tool-call limit before finishing. Please try a more specific request."}
        new.append(final)
        self.store.append(session_id, new)
        return {"answer": final["content"], "tool_trace": trace, "steps": len(trace), "hit_step_limit": True}
    
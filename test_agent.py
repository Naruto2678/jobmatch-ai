import json

from jobmatch import config
from jobmatch.agent import JobAgent
from tests.fakes import FakeLLM, call, turn


def test_tool_loop_and_memory(loaded):
    llm = FakeLLM([turn("", call("search_jobs", query="python backend", k=3)), turn("Here are 3 backend jobs."),
                   turn("", call("search_jobs", query="python backend", location="remote", k=3)), turn("Only remote ones.")])
    agent = JobAgent(llm, loaded)
    r1 = agent.chat("s1", "find backend jobs")
    assert r1["answer"] == "Here are 3 backend jobs." and r1["tool_trace"][0]["results"] == 3
    r2 = agent.chat("s1", "only remote")
    assert r2["tool_trace"][0]["args"]["location"] == "remote"
    # memory: 2nd conversation's first LLM call already contains the 1st exchange
    first_call_of_second_turn = llm.calls[2]
    assert any(m["role"] == "user" and m["content"] == "find backend jobs" for m in first_call_of_second_turn)
    assert any(m["role"] == "tool" for m in first_call_of_second_turn)


def test_sessions_are_isolated(loaded):
    llm = FakeLLM([turn("a"), turn("b")])
    agent = JobAgent(llm, loaded)
    agent.chat("one", "hello from one")
    agent.chat("two", "hello from two")
    assert all(m.get("content") != "hello from one" for m in llm.calls[1])


def test_invalid_tool_args_are_reported_not_crashed(loaded):
    llm = FakeLLM([turn("", call("search_jobs", query="x", k=99)), turn("", call("nope")), turn("done")])
    r = JobAgent(llm, loaded).chat("s", "hi")
    assert [t["ok"] for t in r["tool_trace"]] == [False, False] and r["answer"] == "done"
    tool_msgs = [m for m in llm.calls[-1] if m["role"] == "tool"]
    assert "error" in json.loads(tool_msgs[0]["content"])


def test_empty_results_are_returned_honestly(loaded):
    llm = FakeLLM([turn("", call("search_jobs", query="zzzqqq", location="atlantis")), turn("Nothing found.")])
    r = JobAgent(llm, loaded).chat("s", "find atlantis jobs")
    assert r["tool_trace"][0]["results"] == 0


def test_step_limit(loaded, monkeypatch):
    monkeypatch.setattr(config, "MAX_TOOL_STEPS", 3)
    llm = FakeLLM([turn("", call("search_jobs", query="python"))] * 5)
    r = JobAgent(llm, loaded).chat("s", "loop forever")
    assert r["hit_step_limit"] and r["steps"] == 3


def test_get_job_details(loaded):
    loaded.ensure_fresh()
    jid = loaded.rows[0]["id"]
    llm = FakeLLM([turn("", call("get_job_details", job_id=jid)), turn("ok"), turn("", call("get_job_details", job_id="doesnotexist")), turn("ok")])
    agent = JobAgent(llm, loaded)
    agent.chat("a", "details")
    assert json.loads([m for m in llm.calls[1] if m["role"] == "tool"][-1]["content"])["id"] == jid
    agent.chat("b", "details2")
    assert "error" in json.loads([m for m in llm.calls[3] if m["role"] == "tool"][-1]["content"])

import pytest

from jobmatch.evals import metrics, run_eval


def test_modes_return_ranked_results(loaded):
    for mode in ("keyword", "semantic", "hybrid"):
        res = loaded.search("python backend api developer", mode, 5)
        assert 0 < len(res) <= 5
        assert [r["rank"] for r in res] == list(range(1, len(res) + 1))
    top = loaded.search("react typescript frontend", "hybrid", 5)
    assert any("frontend" in r["title"].lower() for r in top[:3])


def test_filters_apply(loaded):
    res = loaded.search("developer", "hybrid", 20, {"location": "remote", "work_type": "internship"})
    assert res and all("remote" in r["location"].lower() and "internship" in r["work_type"].lower() for r in res)


def test_unknown_mode_and_empty_index(fresh_db):
    from jobmatch.retrieval import Index
    assert Index().search("anything") == []
    with pytest.raises(ValueError):
        idx = Index()
        idx.ensure_fresh()
        idx.rows = [{"id": "x"}]
        idx.rank("q", "bogus")


def test_index_picks_up_new_jobs(loaded, tmp_path):
    n = loaded.size()
    p = tmp_path / "new.csv"
    p.write_text("title,company,location,description\nQuantum Basket Weaver,Zed,Pune,Weaves quantum baskets\n")
    from jobmatch.ingest import ingest_csv
    ingest_csv(str(p))
    assert loaded.size() == n + 1
    assert loaded.search("quantum basket weaver", "keyword", 1)[0]["title"] == "Quantum Basket Weaver"


def test_metric_math():
    m = metrics([5, 1, 2, 3], {1, 3}, 4)
    assert m["precision"] == 0.5 and m["mrr"] == 0.5
    assert 0 < m["ndcg"] < 1
    assert metrics([1, 2], {1, 2}, 2)["ndcg"] == 1.0


def test_run_eval_end_to_end(loaded):
    res = run_eval(loaded)
    assert res["n_queries"] >= 10 and set(res["summary"]) >= {"keyword", "semantic", "hybrid"}
    assert all(0 <= v <= 1 for m in res["summary"].values() for v in m.values())
    assert res["summary"]["hybrid"]["mrr"] > 0.3

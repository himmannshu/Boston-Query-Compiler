"""FastAPI endpoint tests -- monkeypatch plan_question/synthesize to skip Groq entirely, same
spirit as test_cli.py's --plan-file offline tests. Depends on data/processed/*.parquet already
being built (same implicit dependency test_cli.py's offline tests already have).
"""

from fastapi.testclient import TestClient

from boston_query import api
from boston_query.schema import QueryPlan


def test_query_count(monkeypatch):
    monkeypatch.setattr(
        api,
        "plan_question",
        lambda q, model=None: QueryPlan(
            operation="count",
            metric="count",
            filters=[{"field": "neighborhood", "op": "eq", "value": "Dorchester"}],
        ),
    )
    monkeypatch.setattr(api, "synthesize", lambda *a, **k: "42 complaints.")

    with TestClient(api.app) as client:
        resp = client.post("/query", json={"question": "how many potholes in Dorchester?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["abstain"] is False
    assert body["answer"] == "42 complaints."
    assert body["plan"]["operation"] == "count"
    assert isinstance(body["evidence"], list)


def test_query_abstain(monkeypatch):
    monkeypatch.setattr(
        api,
        "plan_question",
        lambda q, model=None: QueryPlan(sufficiency="abstain", abstain_reason="causal question"),
    )

    with TestClient(api.app) as client:
        resp = client.post("/query", json={"question": "why?"})

    assert resp.status_code == 200
    assert resp.json() == {"abstain": True, "reason": "causal question"}

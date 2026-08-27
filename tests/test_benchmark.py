from boston_query.benchmark import _cited_ids_hallucinated, _ground_truth


def test_cited_ids_no_hallucination_when_id_was_retrieved():
    retrieved = [{"source_id": "ALT1555697", "dataset": "building_permits", "text": "..."}]
    answer = "Permit ALT1555697 involves accessibility upgrades."
    assert not _cited_ids_hallucinated(answer, retrieved)


def test_cited_ids_hallucination_detected():
    retrieved = [{"source_id": "ALT1555697", "dataset": "building_permits", "text": "..."}]
    answer = "Permit ALT9999999 involves accessibility upgrades."  # never retrieved
    assert _cited_ids_hallucinated(answer, retrieved)


def test_cited_ids_no_false_positive_on_plain_prose():
    retrieved = [{"source_id": "ALT1555697", "dataset": "building_permits", "text": "..."}]
    answer = "There were 5 permits found involving accessibility upgrades in 2023."
    assert not _cited_ids_hallucinated(answer, retrieved)


def test_ground_truth_abstain_example():
    example = {"sufficiency": "abstain", "abstain_reason": "causal question"}
    gt = _ground_truth(None, example)
    assert gt == {"type": "abstain", "detail": "causal question"}


def test_ground_truth_search_example():
    example = {"operation": "search", "search_query": "accessibility upgrades"}
    gt = _ground_truth(None, example)
    assert gt["type"] == "qualitative"
    assert "accessibility upgrades" in gt["detail"]


def test_ground_truth_numeric_example_executes_real_plan(con):
    example = {
        "operation": "count",
        "dataset": "service_requests",
        "metric": "count",
        "filters": [{"field": "neighborhood", "op": "eq", "value": "Dorchester"}],
    }
    gt = _ground_truth(con, example)
    assert gt["type"] == "numeric"
    assert "7" in gt["detail"]  # 7 Dorchester rows in the mini_311 fixture (see test_sql_templates.py)

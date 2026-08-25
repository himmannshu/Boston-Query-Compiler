import pytest
from pydantic import ValidationError

from boston_query.schema import Filter, QueryPlan


def test_valid_answerable_plan():
    plan = QueryPlan(
        operation="count",
        metric="count",
        filters=[Filter(field="neighborhood", op="eq", value="Dorchester")],
    )
    assert plan.sufficiency == "answerable"


def test_unknown_filter_field_rejected():
    with pytest.raises(ValidationError):
        Filter(field="not_a_real_column", op="eq", value="x")


def test_unknown_group_by_field_rejected():
    with pytest.raises(ValidationError):
        QueryPlan(operation="count", metric="count", group_by=["not_a_real_column"])


def test_abstain_requires_reason():
    with pytest.raises(ValidationError):
        QueryPlan(sufficiency="abstain")


def test_abstain_with_reason_is_valid():
    plan = QueryPlan(sufficiency="abstain", abstain_reason="causal question, can't answer from counts")
    assert plan.operation is None


def test_in_op_requires_list_value():
    with pytest.raises(ValidationError):
        Filter(field="neighborhood", op="in", value="Dorchester")


def test_eq_op_rejects_list_value():
    with pytest.raises(ValidationError):
        Filter(field="neighborhood", op="eq", value=["Dorchester", "Roxbury"])


def test_rank_requires_group_by_and_limit():
    with pytest.raises(ValidationError):
        QueryPlan(operation="rank", metric="count")


def test_trend_requires_grain():
    from boston_query.schema import TimeRange

    with pytest.raises(ValidationError):
        QueryPlan(
            operation="trend",
            metric="count",
            time_range=TimeRange(start="2023-01-01", end="2023-12-31"),
        )


def test_compare_requires_two_targets():
    with pytest.raises(ValidationError):
        QueryPlan(
            operation="compare",
            metric="count",
            compare_targets=[[Filter(field="neighborhood", op="eq", value="Dorchester")]],
        )


def test_answerable_plan_requires_operation():
    with pytest.raises(ValidationError):
        QueryPlan(metric="count")

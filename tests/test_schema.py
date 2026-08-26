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
        QueryPlan(
            operation="count",
            metric="count",
            filters=[Filter(field="not_a_real_column", op="eq", value="x")],
        )


def test_filter_field_from_other_dataset_rejected():
    # `lat` is a real column, but only on vision_zero_crashes -- not valid for service_requests.
    with pytest.raises(ValidationError):
        QueryPlan(
            dataset="service_requests",
            operation="count",
            metric="count",
            filters=[Filter(field="lat", op="eq", value=42.3)],
        )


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


def test_avg_resolution_days_rejected_for_vision_zero():
    with pytest.raises(ValidationError):
        QueryPlan(dataset="vision_zero_crashes", operation="count", metric="avg_resolution_days")


def test_avg_valuation_rejected_for_service_requests():
    with pytest.raises(ValidationError):
        QueryPlan(dataset="service_requests", operation="count", metric="avg_valuation")


def test_avg_valuation_valid_for_building_permits():
    plan = QueryPlan(dataset="building_permits", operation="count", metric="avg_valuation")
    assert plan.sufficiency == "answerable"


def test_search_requires_building_permits_dataset():
    with pytest.raises(ValidationError):
        QueryPlan(dataset="service_requests", operation="search", search_query="accessibility")


def test_search_requires_nonempty_query():
    with pytest.raises(ValidationError):
        QueryPlan(dataset="building_permits", operation="search", search_query="  ")


def test_search_valid_plan():
    plan = QueryPlan(dataset="building_permits", operation="search", search_query="accessibility ramp", search_limit=5)
    assert plan.sufficiency == "answerable"


def test_cross_dataset_requires_secondary_dataset():
    with pytest.raises(ValidationError):
        QueryPlan(operation="cross_dataset", radius_meters=500, time_window_days=1)


def test_cross_dataset_requires_different_datasets():
    with pytest.raises(ValidationError):
        QueryPlan(
            operation="cross_dataset",
            dataset="service_requests",
            secondary_dataset="service_requests",
            radius_meters=500,
            time_window_days=1,
        )


def test_cross_dataset_requires_radius_and_window():
    with pytest.raises(ValidationError):
        QueryPlan(
            operation="cross_dataset",
            dataset="service_requests",
            secondary_dataset="vision_zero_crashes",
        )


def test_cross_dataset_valid_plan():
    plan = QueryPlan(
        operation="cross_dataset",
        dataset="service_requests",
        secondary_dataset="vision_zero_crashes",
        radius_meters=500,
        time_window_days=1,
    )
    assert plan.sufficiency == "answerable"


def test_cross_dataset_secondary_filter_field_validated():
    with pytest.raises(ValidationError):
        QueryPlan(
            operation="cross_dataset",
            dataset="service_requests",
            secondary_dataset="vision_zero_crashes",
            secondary_filters=[Filter(field="neighborhood", op="eq", value="Dorchester")],
            radius_meters=500,
            time_window_days=1,
        )

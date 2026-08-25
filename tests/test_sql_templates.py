"""No network, no LLM: hand-built QueryPlans run against tests/fixtures/mini_311.csv, with
expected values precomputed by hand (see the fixture file's row-by-row comments in this module's
docstrings and the plan comments below)."""

from boston_query.schema import Filter, QueryPlan, TimeRange
from boston_query.sql_templates import build_sql


def test_count_simple(con):
    # Dorchester + Pothole + 2022 -> rows 1, 2, 20 = 3
    plan = QueryPlan(
        operation="count",
        metric="count",
        filters=[
            Filter(field="neighborhood", op="eq", value="Dorchester"),
            Filter(field="reason", op="eq", value="Pothole"),
        ],
        time_range=TimeRange(start="2022-01-01", end="2022-12-31"),
    )
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    assert result[0] == 3


def test_count_no_filters(con):
    plan = QueryPlan(operation="count", metric="count")
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    assert result[0] == 20


def test_count_group_by(con):
    plan = QueryPlan(
        operation="count",
        metric="count",
        filters=[Filter(field="reason", op="eq", value="Pothole")],
        group_by=["neighborhood"],
    )
    sql, params = build_sql(plan)
    rows = dict(con.execute(sql, params).fetchall())
    # Dorchester: 1, 2, 20 = 3; Roxbury: 3, 19 = 2
    assert rows == {"Dorchester": 3, "Roxbury": 2}


def test_rank_top1_desc(con):
    # Pothole by neighborhood in 2022: Dorchester=3, Roxbury=2 -> top 1 desc is Dorchester
    plan = QueryPlan(
        operation="rank",
        metric="count",
        filters=[Filter(field="reason", op="eq", value="Pothole")],
        group_by=["neighborhood"],
        time_range=TimeRange(start="2022-01-01", end="2022-12-31"),
        rank_limit=1,
        rank_direction="desc",
    )
    sql, params = build_sql(plan)
    rows = con.execute(sql, params).fetchall()
    assert rows == [("Dorchester", 3)]


def test_rank_asc(con):
    plan = QueryPlan(
        operation="rank",
        metric="count",
        filters=[Filter(field="reason", op="eq", value="Pothole")],
        group_by=["neighborhood"],
        time_range=TimeRange(start="2022-01-01", end="2022-12-31"),
        rank_limit=1,
        rank_direction="asc",
    )
    sql, params = build_sql(plan)
    rows = con.execute(sql, params).fetchall()
    assert rows == [("Roxbury", 2)]


def test_trend_monthly(con):
    # Sanitation in 2023: June (rows 7, 8) = 2, July (row 9) = 1
    plan = QueryPlan(
        operation="trend",
        metric="count",
        filters=[Filter(field="reason", op="eq", value="Sanitation")],
        time_range=TimeRange(start="2023-01-01", end="2023-12-31", grain="month"),
    )
    sql, params = build_sql(plan)
    rows = con.execute(sql, params).fetchall()
    counts = {bucket.month: value for bucket, value in rows}
    assert counts == {6: 2, 7: 1}


def test_compare_two_neighborhoods(con):
    # Noise Disturbance in 2023: Dorchester (rows 4, 5) = 2, Roxbury (row 6) = 1
    plan = QueryPlan(
        operation="compare",
        metric="count",
        compare_targets=[
            [
                Filter(field="neighborhood", op="eq", value="Dorchester"),
                Filter(field="reason", op="eq", value="Noise Disturbance"),
                Filter(field="open_dt", op="gte", value="2023-01-01"),
                Filter(field="open_dt", op="lte", value="2023-12-31"),
            ],
            [
                Filter(field="neighborhood", op="eq", value="Roxbury"),
                Filter(field="reason", op="eq", value="Noise Disturbance"),
                Filter(field="open_dt", op="gte", value="2023-01-01"),
                Filter(field="open_dt", op="lte", value="2023-12-31"),
            ],
        ],
    )
    sql, params = build_sql(plan)
    rows = con.execute(sql, params).fetchall()
    assert rows == [(0, 2), (1, 1)]


def test_compare_avg_resolution_days(con):
    # Graffiti closed in 2024: row 10 = 7 days, row 11 = 4 days -> avg 5.5; single side is enough
    # to check the metric math, second side reuses Sanitation closed cases (2023) as a control.
    plan = QueryPlan(
        operation="compare",
        metric="avg_resolution_days",
        compare_targets=[
            [
                Filter(field="reason", op="eq", value="Graffiti"),
                Filter(field="case_status", op="eq", value="Closed"),
            ],
            [
                Filter(field="reason", op="eq", value="Sanitation"),
                Filter(field="case_status", op="eq", value="Closed"),
            ],
        ],
    )
    sql, params = build_sql(plan)
    rows = con.execute(sql, params).fetchall()
    assert rows[0] == (0, 5.5)


def test_lookup_orders_by_open_dt_desc(con):
    plan = QueryPlan(
        operation="lookup",
        filters=[
            Filter(field="neighborhood", op="eq", value="East Boston"),
            Filter(field="reason", op="eq", value="Housing"),
        ],
    )
    sql, params = build_sql(plan)
    rows = con.execute(sql, params).fetchall()
    ids = [r[0] for r in rows]
    assert ids == [12, 13]


def test_filter_in_op(con):
    plan = QueryPlan(
        operation="count",
        metric="count",
        filters=[Filter(field="neighborhood", op="in", value=["Dorchester", "Roxbury"])],
    )
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    # Dorchester: 1,2,4,5,17,18,20 = 7; Roxbury: 3,6,7,19 = 4 -> 11
    assert result[0] == 11


def test_filter_contains_op(con):
    plan = QueryPlan(
        operation="count",
        metric="count",
        filters=[Filter(field="type", op="contains", value="Noise")],
    )
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    assert result[0] == 2  # rows 4, 5 (type contains "Noise"); row 6 is "Loud Parties/Music/People"

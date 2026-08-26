"""Vision Zero standalone operations + cross_dataset proximity joins, against the fixtures in
tests/fixtures/mini_311.csv and tests/fixtures/mini_vision_zero.csv. See those files for the raw
data; expected values below are precomputed by hand."""

from boston_query.schema import Filter, QueryPlan, TimeRange
from boston_query.sql_templates import build_sql


def test_count_vision_zero_by_mode_type(con):
    # mv: crashes 1, 4, 5 = 3
    plan = QueryPlan(
        dataset="vision_zero_crashes",
        operation="count",
        metric="count",
        filters=[Filter(field="mode_type", op="eq", value="mv")],
    )
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    assert result[0] == 3


def test_trend_vision_zero_monthly(con):
    # 2022: Jan (crash 4 on 01-05, crash 1 on 01-06) = 2, Feb (crash 2) = 1, Jun (crash 3) = 1
    plan = QueryPlan(
        dataset="vision_zero_crashes",
        operation="trend",
        metric="count",
        time_range=TimeRange(start="2022-01-01", end="2022-12-31", grain="month"),
    )
    sql, params = build_sql(plan)
    rows = con.execute(sql, params).fetchall()
    counts = {bucket.month: value for bucket, value in rows}
    assert counts == {1: 2, 2: 1, 6: 1}


def test_lookup_vision_zero(con):
    plan = QueryPlan(
        dataset="vision_zero_crashes",
        operation="lookup",
        filters=[Filter(field="location_type", op="eq", value="Street")],
    )
    sql, params = build_sql(plan)
    rows = con.execute(sql, params).fetchall()
    ids = [r[0] for r in rows]
    # ordered by dispatch_ts DESC: crash3 (Jun 1), crash2 (Feb 16), crash1 (Jan 6), crash4 (Jan 5)
    assert ids == [3, 2, 1, 4]


def test_cross_dataset_count_potholes_near_crashes(con):
    # Dorchester pothole complaints (rows 1, 2, 20) within 500m and 5 days of a crash:
    # row1 (2022-01-05, Dorchester coords) <-> crash1 (2022-01-06, same coords) = 1 day apart, match
    # row2 (2022-02-15, Dorchester coords) <-> crash2 (2022-02-16, same coords) = 1 day apart, match
    # row20 (2022-10-01, Dorchester coords) <-> no crash within 5 days -> no match
    plan = QueryPlan(
        dataset="service_requests",
        operation="cross_dataset",
        filters=[
            Filter(field="type", op="eq", value="Request for Pothole Repair"),
            Filter(field="neighborhood", op="eq", value="Dorchester"),
        ],
        time_range=TimeRange(start="2022-01-01", end="2022-12-31"),
        secondary_dataset="vision_zero_crashes",
        radius_meters=500,
        time_window_days=5,
    )
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    assert result[0] == 2


def test_cross_dataset_far_away_same_day_crash_not_counted(con):
    # row1 (case_enquiry_id=1, 2022-01-05, Dorchester coords) vs crash4 (2022-01-05, same day,
    # but Beacon Hill coords ~6.7km away). A 0-day time window makes them time-eligible, so if this
    # matched it could only be because the radius check is broken -- isolates radius from time.
    plan = QueryPlan(
        dataset="service_requests",
        operation="cross_dataset",
        filters=[Filter(field="case_enquiry_id", op="eq", value=1)],
        secondary_dataset="vision_zero_crashes",
        radius_meters=500,
        time_window_days=0,
    )
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    assert result[0] == 0


def test_cross_dataset_close_crash_within_window_counted(con):
    # Same row1, but widen the time window to 1 day -- now crash1 (same coords as row1, 1 day
    # later) is both spatially and temporally eligible. Isolates time-window inclusion from radius.
    plan = QueryPlan(
        dataset="service_requests",
        operation="cross_dataset",
        filters=[Filter(field="case_enquiry_id", op="eq", value=1)],
        secondary_dataset="vision_zero_crashes",
        radius_meters=500,
        time_window_days=1,
    )
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    assert result[0] == 1


def test_cross_dataset_excludes_crash_outside_time_window(con):
    # Same filters, but a 0-day window excludes the 1-day-apart matches entirely.
    plan = QueryPlan(
        dataset="service_requests",
        operation="cross_dataset",
        filters=[
            Filter(field="type", op="eq", value="Request for Pothole Repair"),
            Filter(field="neighborhood", op="eq", value="Dorchester"),
        ],
        time_range=TimeRange(start="2022-01-01", end="2022-12-31"),
        secondary_dataset="vision_zero_crashes",
        radius_meters=500,
        time_window_days=0,
    )
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    assert result[0] == 0


def test_cross_dataset_group_by_neighborhood(con):
    # Same pothole filter, but grouped by neighborhood and widened to include Roxbury (rows 3, 19)
    # -- Roxbury has no nearby crash in the fixture at all, so it should be entirely absent from
    # results (EXISTS-filtered join, not a left join), leaving only Dorchester.
    plan = QueryPlan(
        dataset="service_requests",
        operation="cross_dataset",
        filters=[Filter(field="type", op="eq", value="Request for Pothole Repair")],
        time_range=TimeRange(start="2022-01-01", end="2022-12-31"),
        group_by=["neighborhood"],
        secondary_dataset="vision_zero_crashes",
        radius_meters=500,
        time_window_days=5,
    )
    sql, params = build_sql(plan)
    rows = con.execute(sql, params).fetchall()
    assert rows == [("Dorchester", 2)]


def test_cross_dataset_secondary_filters_applied(con):
    # Same as the base pothole test, but secondary_filters restricts to mode_type='ped' -- only
    # crash2 (ped) qualifies, crash1 (mv) is filtered out, so only row2 (matched to crash2) counts.
    plan = QueryPlan(
        dataset="service_requests",
        operation="cross_dataset",
        filters=[
            Filter(field="type", op="eq", value="Request for Pothole Repair"),
            Filter(field="neighborhood", op="eq", value="Dorchester"),
        ],
        time_range=TimeRange(start="2022-01-01", end="2022-12-31"),
        secondary_dataset="vision_zero_crashes",
        secondary_filters=[Filter(field="mode_type", op="eq", value="ped")],
        radius_meters=500,
        time_window_days=5,
    )
    sql, params = build_sql(plan)
    result = con.execute(sql, params).fetchone()
    assert result[0] == 1

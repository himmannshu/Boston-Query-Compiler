"""QueryPlan -> parameterized DuckDB SQL.

Deliberately no free-form SQL generation: each operation has a fixed template, and every filter
*value* is bound as a DuckDB named parameter, never string-interpolated. The only things ever
interpolated directly into SQL text are column/field names, table names, and enum-like values
(rank direction, time grain) that were already validated by schema.py's Pydantic model (against a
per-dataset whitelist) before reaching here.
"""

from __future__ import annotations

from collections.abc import Callable

from .schema import DATE_COLUMN, ID_COLUMN, LATLON_COLUMNS, Dataset, Filter, FilterOp, QueryPlan, TimeRange

TABLE: dict[Dataset, str] = {
    "service_requests": "service_requests",
    "vision_zero_crashes": "vision_zero_crashes",
    "building_permits": "building_permits",
}
LOOKUP_DEFAULT_LIMIT = 20

_OP_SQL: dict[FilterOp, str] = {
    FilterOp.EQ: "=",
    FilterOp.NEQ: "!=",
    FilterOp.GT: ">",
    FilterOp.GTE: ">=",
    FilterOp.LT: "<",
    FilterOp.LTE: "<=",
}


def _metric_sql(metric: str | None) -> str:
    if metric == "avg_resolution_days":
        return "AVG(date_diff('day', open_dt, closed_dt))"
    if metric == "avg_valuation":
        return "AVG(declared_valuation)"
    return "COUNT(*)"


def build_where_clause(
    filters: list[Filter], dataset: Dataset, time_range: TimeRange | None = None, prefix: str = ""
) -> tuple[str, dict]:
    clauses: list[str] = []
    params: dict = {}

    for i, f in enumerate(filters):
        pname = f"{prefix}p{i}"
        if f.op == FilterOp.IN:
            clauses.append(f"{f.field} IN (SELECT UNNEST(${pname}))")
            params[pname] = f.value
        elif f.op == FilterOp.CONTAINS:
            clauses.append(f"{f.field} ILIKE ${pname}")
            params[pname] = f"%{f.value}%"
        else:
            clauses.append(f"{f.field} {_OP_SQL[f.op]} ${pname}")
            params[pname] = f.value

    if time_range is not None:
        date_col = DATE_COLUMN[dataset]
        if time_range.start:
            clauses.append(f"CAST({date_col} AS DATE) >= ${prefix}t_start")
            params[f"{prefix}t_start"] = time_range.start
        if time_range.end:
            clauses.append(f"CAST({date_col} AS DATE) <= ${prefix}t_end")
            params[f"{prefix}t_end"] = time_range.end

    if not clauses:
        return "TRUE", params
    return " AND ".join(clauses), params


def build_lookup(plan: QueryPlan) -> tuple[str, dict]:
    table = TABLE[plan.dataset]
    date_col = DATE_COLUMN[plan.dataset]
    where_sql, params = build_where_clause(plan.filters, plan.dataset, plan.time_range)
    params["_limit"] = LOOKUP_DEFAULT_LIMIT
    sql = f"SELECT * FROM {table} WHERE {where_sql} ORDER BY {date_col} DESC LIMIT $_limit"
    return sql, params


def build_count(plan: QueryPlan) -> tuple[str, dict]:
    table = TABLE[plan.dataset]
    where_sql, params = build_where_clause(plan.filters, plan.dataset, plan.time_range)
    metric_sql = _metric_sql(plan.metric)
    if plan.group_by:
        gb = ", ".join(plan.group_by)
        sql = (
            f"SELECT {gb}, {metric_sql} AS value FROM {table} "
            f"WHERE {where_sql} GROUP BY {gb} ORDER BY {gb}"
        )
    else:
        sql = f"SELECT {metric_sql} AS value FROM {table} WHERE {where_sql}"
    return sql, params


def build_rank(plan: QueryPlan) -> tuple[str, dict]:
    table = TABLE[plan.dataset]
    where_sql, params = build_where_clause(plan.filters, plan.dataset, plan.time_range)
    metric_sql = _metric_sql(plan.metric)
    gb = plan.group_by[0]
    direction = "DESC" if plan.rank_direction == "desc" else "ASC"
    params["_limit"] = plan.rank_limit
    sql = (
        f"SELECT {gb}, {metric_sql} AS value FROM {table} "
        f"WHERE {where_sql} GROUP BY {gb} ORDER BY value {direction} LIMIT $_limit"
    )
    return sql, params


def build_trend(plan: QueryPlan) -> tuple[str, dict]:
    table = TABLE[plan.dataset]
    date_col = DATE_COLUMN[plan.dataset]
    where_sql, params = build_where_clause(plan.filters, plan.dataset, plan.time_range)
    metric_sql = _metric_sql(plan.metric)
    grain = plan.time_range.grain
    sql = (
        f"SELECT date_trunc('{grain}', {date_col}) AS bucket, {metric_sql} AS value "
        f"FROM {table} WHERE {where_sql} GROUP BY bucket ORDER BY bucket"
    )
    return sql, params


def build_compare(plan: QueryPlan) -> tuple[str, dict]:
    table = TABLE[plan.dataset]
    metric_sql = _metric_sql(plan.metric)
    parts: list[str] = []
    params: dict = {}
    for i, side_filters in enumerate(plan.compare_targets):
        where_sql, side_params = build_where_clause(side_filters, plan.dataset, None, prefix=f"s{i}_")
        parts.append(f"SELECT {i} AS side, {metric_sql} AS value FROM {table} WHERE {where_sql}")
        params.update(side_params)
    sql = " UNION ALL ".join(parts) + " ORDER BY side"
    return sql, params


def _haversine_meters_sql(lat1: str, lon1: str, lat2: str, lon2: str) -> str:
    """SQL expression computing great-circle distance in meters between two lat/lon columns.
    Plain math (radians/sin/cos/asin/sqrt), no spatial extension -- see schema_notes.md for why."""
    return (
        "6371000 * 2 * asin(sqrt("
        f"pow(sin(radians({lat2} - {lat1}) / 2), 2) + "
        f"cos(radians({lat1})) * cos(radians({lat2})) * pow(sin(radians({lon2} - {lon1}) / 2), 2)"
        "))"
    )


# Boston sits at ~42.2-42.4 deg N. A bounding-box pre-filter (cheap range comparisons) prunes
# candidate pairs before the expensive haversine trig runs on each one -- without it, an
# unfiltered cross_dataset join (hundreds of thousands x tens of thousands of rows) takes minutes;
# with it, seconds. cos(43 deg) is used (rather than Boston's actual ~42.3 deg) to keep the box a
# guaranteed superset of the true radius -- a slightly wider box costs a few more haversine calls
# at the margin, never a missed true match.
_METERS_PER_DEGREE_LAT = 111_320
_METERS_PER_DEGREE_LON_AT_BOSTON_LATITUDE = 111_320 * 0.7314  # cos(43 deg), conservative


def build_cross_dataset(plan: QueryPlan) -> tuple[str, dict]:
    primary_table = TABLE[plan.dataset]
    secondary_table = TABLE[plan.secondary_dataset]
    primary_id = ID_COLUMN[plan.dataset]
    primary_date = DATE_COLUMN[plan.dataset]
    secondary_date = DATE_COLUMN[plan.secondary_dataset]
    p_lat, p_lon = LATLON_COLUMNS[plan.dataset]
    s_lat, s_lon = LATLON_COLUMNS[plan.secondary_dataset]

    primary_where, params = build_where_clause(plan.filters, plan.dataset, plan.time_range, prefix="p_")
    secondary_where, secondary_params = build_where_clause(
        plan.secondary_filters, plan.secondary_dataset, None, prefix="s_"
    )
    params.update(secondary_params)
    params["_radius"] = plan.radius_meters
    params["_days"] = plan.time_window_days
    params["_lat_delta"] = plan.radius_meters / _METERS_PER_DEGREE_LAT
    params["_lon_delta"] = plan.radius_meters / _METERS_PER_DEGREE_LON_AT_BOSTON_LATITUDE

    distance_sql = _haversine_meters_sql(f"p.{p_lat}", f"p.{p_lon}", f"s.{s_lat}", f"s.{s_lon}")
    bbox_sql = (
        f"s.{s_lat} BETWEEN p.{p_lat} - $_lat_delta AND p.{p_lat} + $_lat_delta "
        f"AND s.{s_lon} BETWEEN p.{p_lon} - $_lon_delta AND p.{p_lon} + $_lon_delta"
    )
    exists_clause = (
        f"EXISTS (SELECT 1 FROM {secondary_table} s WHERE {secondary_where} "
        f"AND {bbox_sql} "
        f"AND {distance_sql} <= $_radius "
        f"AND ABS(date_diff('day', CAST(p.{primary_date} AS DATE), CAST(s.{secondary_date} AS DATE))) <= $_days)"
    )

    if plan.group_by:
        gb = ", ".join(f"p.{g}" for g in plan.group_by)
        sql = (
            f"SELECT {gb}, COUNT(DISTINCT p.{primary_id}) AS value FROM {primary_table} p "
            f"WHERE {primary_where} AND {exists_clause} GROUP BY {gb} ORDER BY value DESC"
        )
    else:
        sql = (
            f"SELECT COUNT(DISTINCT p.{primary_id}) AS value FROM {primary_table} p "
            f"WHERE {primary_where} AND {exists_clause}"
        )
    return sql, params


BUILDERS: dict[str, Callable[[QueryPlan], tuple[str, dict]]] = {
    "lookup": build_lookup,
    "count": build_count,
    "rank": build_rank,
    "compare": build_compare,
    "trend": build_trend,
    "cross_dataset": build_cross_dataset,
}


def build_sql(plan: QueryPlan) -> tuple[str, dict]:
    if plan.sufficiency == "abstain":
        raise ValueError("Cannot build SQL for an abstaining plan")
    return BUILDERS[plan.operation](plan)

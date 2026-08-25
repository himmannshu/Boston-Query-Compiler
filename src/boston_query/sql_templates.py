"""QueryPlan -> parameterized DuckDB SQL.

Deliberately no free-form SQL generation: each operation has a fixed template, and every filter
*value* is bound as a DuckDB named parameter, never string-interpolated. The only things ever
interpolated directly into SQL text are column/field names and enum-like values (rank direction,
time grain) that were already validated by schema.py's Pydantic model before reaching here.
"""

from __future__ import annotations

from collections.abc import Callable

from .schema import Filter, FilterOp, QueryPlan, TimeRange

TABLE = "service_requests"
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
    return "COUNT(*)"


def _build_where(
    filters: list[Filter], time_range: TimeRange | None = None, prefix: str = ""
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
        if time_range.start:
            clauses.append(f"CAST({TABLE}.open_dt AS DATE) >= ${prefix}t_start")
            params[f"{prefix}t_start"] = time_range.start
        if time_range.end:
            clauses.append(f"CAST({TABLE}.open_dt AS DATE) <= ${prefix}t_end")
            params[f"{prefix}t_end"] = time_range.end

    if not clauses:
        return "TRUE", params
    return " AND ".join(clauses), params


def build_lookup(plan: QueryPlan) -> tuple[str, dict]:
    where_sql, params = _build_where(plan.filters, plan.time_range)
    params["_limit"] = LOOKUP_DEFAULT_LIMIT
    sql = f"SELECT * FROM {TABLE} WHERE {where_sql} ORDER BY open_dt DESC LIMIT $_limit"
    return sql, params


def build_count(plan: QueryPlan) -> tuple[str, dict]:
    where_sql, params = _build_where(plan.filters, plan.time_range)
    metric_sql = _metric_sql(plan.metric)
    if plan.group_by:
        gb = ", ".join(plan.group_by)
        sql = (
            f"SELECT {gb}, {metric_sql} AS value FROM {TABLE} "
            f"WHERE {where_sql} GROUP BY {gb} ORDER BY {gb}"
        )
    else:
        sql = f"SELECT {metric_sql} AS value FROM {TABLE} WHERE {where_sql}"
    return sql, params


def build_rank(plan: QueryPlan) -> tuple[str, dict]:
    where_sql, params = _build_where(plan.filters, plan.time_range)
    metric_sql = _metric_sql(plan.metric)
    gb = plan.group_by[0]
    direction = "DESC" if plan.rank_direction == "desc" else "ASC"
    params["_limit"] = plan.rank_limit
    sql = (
        f"SELECT {gb}, {metric_sql} AS value FROM {TABLE} "
        f"WHERE {where_sql} GROUP BY {gb} ORDER BY value {direction} LIMIT $_limit"
    )
    return sql, params


def build_trend(plan: QueryPlan) -> tuple[str, dict]:
    where_sql, params = _build_where(plan.filters, plan.time_range)
    metric_sql = _metric_sql(plan.metric)
    grain = plan.time_range.grain
    sql = (
        f"SELECT date_trunc('{grain}', open_dt) AS bucket, {metric_sql} AS value "
        f"FROM {TABLE} WHERE {where_sql} GROUP BY bucket ORDER BY bucket"
    )
    return sql, params


def build_compare(plan: QueryPlan) -> tuple[str, dict]:
    metric_sql = _metric_sql(plan.metric)
    parts: list[str] = []
    params: dict = {}
    for i, side_filters in enumerate(plan.compare_targets):
        where_sql, side_params = _build_where(side_filters, None, prefix=f"s{i}_")
        parts.append(f"SELECT {i} AS side, {metric_sql} AS value FROM {TABLE} WHERE {where_sql}")
        params.update(side_params)
    sql = " UNION ALL ".join(parts) + " ORDER BY side"
    return sql, params


BUILDERS: dict[str, Callable[[QueryPlan], tuple[str, dict]]] = {
    "lookup": build_lookup,
    "count": build_count,
    "rank": build_rank,
    "compare": build_compare,
    "trend": build_trend,
}


def build_sql(plan: QueryPlan) -> tuple[str, dict]:
    if plan.sufficiency == "abstain":
        raise ValueError("Cannot build SQL for an abstaining plan")
    return BUILDERS[plan.operation](plan)

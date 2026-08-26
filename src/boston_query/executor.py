"""Runs QueryPlan-derived SQL against DuckDB and returns the literal computed Evidence.

The synthesizer is only ever shown what this module returns — it never sees raw rows beyond what's
here, and it's never asked to compute anything itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb

from .schema import Dataset, QueryPlan
from .sql_templates import TABLE, build_sql

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
DEFAULT_PARQUET_PATHS: dict[Dataset, Path] = {
    "service_requests": PROCESSED_DIR / "service_requests.parquet",
    "vision_zero_crashes": PROCESSED_DIR / "vision_zero_crashes.parquet",
    "building_permits": PROCESSED_DIR / "building_permits.parquet",
}


@dataclass
class Evidence:
    sql: str
    params: dict
    columns: list[str]
    rows: list[tuple]

    def as_dicts(self) -> list[dict]:
        return [dict(zip(self.columns, row, strict=True)) for row in self.rows]


def connect(parquet_paths: dict[Dataset, Path] = DEFAULT_PARQUET_PATHS) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for dataset, path in parquet_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python -m boston_query.data_prep` first."
            )
        con.execute(f"CREATE VIEW {TABLE[dataset]} AS SELECT * FROM '{path.as_posix()}'")
    return con


def execute_plan(con: duckdb.DuckDBPyConnection, plan: QueryPlan) -> Evidence:
    if plan.operation == "search":
        from . import retrieval

        result = retrieval.search(plan)
        return Evidence(
            sql="<contextual retrieval: BM25 + dense embeddings + RRF + cross-encoder rerank over building_permits.comments>",
            params={"search_query": plan.search_query, "search_limit": plan.search_limit or 10},
            columns=result.columns,
            rows=result.rows,
        )

    sql, params = build_sql(plan)
    result = con.execute(sql, params)
    columns = [d[0] for d in result.description]
    rows = result.fetchall()
    return Evidence(sql=sql, params=params, columns=columns, rows=rows)

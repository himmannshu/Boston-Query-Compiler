"""QueryPlan: the structured, typed contract between the LLM planner and the DuckDB executor.

The planner emits one of these (as JSON); the executor only ever runs SQL templates parameterized
by a validated QueryPlan, never free-form LLM-generated SQL. See CLAUDE.md for the rationale.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, model_validator

Dataset = Literal["service_requests", "vision_zero_crashes", "building_permits"]

# Source of truth: data/schema_notes.md, confirmed against the actual downloaded source CSVs.
# Columns kept in data/processed/*.parquet by data_prep.py. Keyed per dataset because the tables
# do NOT share column names for the same concept (e.g. latitude/longitude vs lat/long vs
# y_latitude/x_longitude, open_dt vs dispatch_ts vs issued_date, neighborhood vs city) -- see
# schema_notes.md's cross-dataset mismatch table.
KNOWN_COLUMNS: dict[Dataset, frozenset[str]] = {
    "service_requests": frozenset(
        {
            "case_enquiry_id",
            "open_dt",
            "closed_dt",
            "case_status",
            "on_time",
            "subject",
            "reason",
            "type",
            "neighborhood",
            "location",
            "latitude",
            "longitude",
        }
    ),
    "vision_zero_crashes": frozenset(
        {
            "crash_id",
            "dispatch_ts",
            "mode_type",
            "location_type",
            "street",
            "lat",
            "long",
        }
    ),
    "building_permits": frozenset(
        {
            "permitnumber",
            "worktype",
            "permittypedescr",
            "comments",
            "declared_valuation",
            "issued_date",
            "status",
            "occupancytype",
            "sq_feet",
            "address",
            "city",
            "zip",
            "y_latitude",
            "x_longitude",
        }
    ),
}

# Dataset-specific column roles the SQL template layer needs (see sql_templates.py).
DATE_COLUMN: dict[Dataset, str] = {
    "service_requests": "open_dt",
    "vision_zero_crashes": "dispatch_ts",
    "building_permits": "issued_date",
}
LATLON_COLUMNS: dict[Dataset, tuple[str, str]] = {
    "service_requests": ("latitude", "longitude"),
    "vision_zero_crashes": ("lat", "long"),
    "building_permits": ("y_latitude", "x_longitude"),
}
ID_COLUMN: dict[Dataset, str] = {
    "service_requests": "case_enquiry_id",
    "vision_zero_crashes": "crash_id",
    "building_permits": "permitnumber",
}

Operation = Literal["lookup", "count", "rank", "compare", "trend", "cross_dataset", "search"]
Metric = Literal["count", "avg_resolution_days", "avg_valuation"]
Grain = Literal["day", "week", "month", "year"]


class FilterOp(str, Enum):
    EQ = "eq"
    NEQ = "neq"
    IN = "in"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    CONTAINS = "contains"


class Filter(BaseModel):
    field: str
    op: FilterOp
    value: str | int | float | list[str]

    @model_validator(mode="after")
    def in_requires_list(self) -> "Filter":
        if self.op == FilterOp.IN and not isinstance(self.value, list):
            raise ValueError("op 'in' requires a list value")
        if self.op != FilterOp.IN and isinstance(self.value, list):
            raise ValueError(f"op {self.op!r} does not accept a list value")
        return self


def _check_fields_known(fields: list[str], dataset: Dataset, label: str) -> None:
    unknown = [f for f in fields if f not in KNOWN_COLUMNS[dataset]]
    if unknown:
        raise ValueError(f"Unknown {label} field(s) {unknown} for dataset {dataset!r}; must be in {sorted(KNOWN_COLUMNS[dataset])}")


class TimeRange(BaseModel):
    start: str | None = None
    end: str | None = None
    grain: Grain | None = None


class QueryPlan(BaseModel):
    operation: Operation | None = None
    dataset: Dataset = "service_requests"
    metric: Metric | None = None
    filters: list[Filter] = []
    group_by: list[str] = []
    time_range: TimeRange | None = None
    rank_limit: int | None = None
    rank_direction: Literal["asc", "desc"] | None = None
    compare_targets: list[list[Filter]] | None = None

    # cross_dataset only: a proximity (lat/lon distance + time window) join from `dataset`/
    # `filters` (the primary side) to `secondary_dataset`/`secondary_filters` (the other side).
    secondary_dataset: Dataset | None = None
    secondary_filters: list[Filter] = []
    radius_meters: float | None = None
    time_window_days: float | None = None

    # search only: contextual retrieval (BM25 + dense embeddings + RRF + rerank) over
    # building_permits' free-text `comments`, optionally narrowed by `filters`/`time_range`.
    search_query: str | None = None
    search_limit: int | None = None

    sufficiency: Literal["answerable", "abstain"] = "answerable"
    abstain_reason: str | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> "QueryPlan":
        if self.sufficiency == "abstain":
            if not self.abstain_reason:
                raise ValueError("abstain_reason is required when sufficiency == 'abstain'")
            return self

        # answerable plans must actually be executable
        if self.operation is None:
            raise ValueError("operation is required when sufficiency == 'answerable'")

        _check_fields_known([f.field for f in self.filters], self.dataset, "filters")
        _check_fields_known(self.group_by, self.dataset, "group_by")

        if self.metric == "avg_resolution_days" and self.dataset != "service_requests":
            raise ValueError("avg_resolution_days is only meaningful for service_requests (needs open_dt/closed_dt)")
        if self.metric == "avg_valuation" and self.dataset != "building_permits":
            raise ValueError("avg_valuation is only meaningful for building_permits (needs declared_valuation)")

        if self.operation not in ("compare", "lookup", "cross_dataset", "search") and self.metric is None:
            raise ValueError(f"metric is required for operation {self.operation!r}")
        if self.operation == "rank" and not self.group_by:
            raise ValueError("rank requires at least one group_by field")
        if self.operation == "rank" and (self.rank_limit is None or self.rank_direction is None):
            raise ValueError("rank requires rank_limit and rank_direction")
        if self.operation == "trend" and (self.time_range is None or self.time_range.grain is None):
            raise ValueError("trend requires time_range.grain")
        if self.operation == "compare":
            if not self.compare_targets or len(self.compare_targets) < 2:
                raise ValueError("compare requires at least 2 compare_targets")
            if self.metric is None:
                raise ValueError("compare requires a metric")
            for side in self.compare_targets:
                _check_fields_known([f.field for f in side], self.dataset, "compare_targets")
        if self.operation == "cross_dataset":
            if self.secondary_dataset is None:
                raise ValueError("cross_dataset requires secondary_dataset")
            if self.secondary_dataset == self.dataset:
                raise ValueError("cross_dataset requires dataset and secondary_dataset to differ")
            if self.radius_meters is None or self.radius_meters <= 0:
                raise ValueError("cross_dataset requires a positive radius_meters")
            if self.time_window_days is None or self.time_window_days < 0:
                raise ValueError("cross_dataset requires a non-negative time_window_days")
            _check_fields_known(
                [f.field for f in self.secondary_filters], self.secondary_dataset, "secondary_filters"
            )
        if self.operation == "search":
            if self.dataset != "building_permits":
                raise ValueError("search is only supported for dataset='building_permits' (the only indexed dataset)")
            if not self.search_query or not self.search_query.strip():
                raise ValueError("search requires a non-empty search_query")
        return self

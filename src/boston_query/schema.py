"""QueryPlan: the structured, typed contract between the LLM planner and the DuckDB executor.

The planner emits one of these (as JSON); the executor only ever runs SQL templates parameterized
by a validated QueryPlan, never free-form LLM-generated SQL. See CLAUDE.md for the rationale.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator

# Source of truth: data/schema_notes.md, confirmed against the actual downloaded 311 CSVs.
# Columns kept in data/processed/service_requests.parquet by data_prep.py.
KNOWN_COLUMNS: frozenset[str] = frozenset(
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
)

Operation = Literal["lookup", "count", "rank", "compare", "trend"]
Metric = Literal["count", "avg_resolution_days"]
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

    @field_validator("field")
    @classmethod
    def field_is_known(cls, v: str) -> str:
        if v not in KNOWN_COLUMNS:
            raise ValueError(f"Unknown field {v!r}; must be one of {sorted(KNOWN_COLUMNS)}")
        return v

    @model_validator(mode="after")
    def in_requires_list(self) -> "Filter":
        if self.op == FilterOp.IN and not isinstance(self.value, list):
            raise ValueError("op 'in' requires a list value")
        if self.op != FilterOp.IN and isinstance(self.value, list):
            raise ValueError(f"op {self.op!r} does not accept a list value")
        return self


class TimeRange(BaseModel):
    start: str | None = None
    end: str | None = None
    grain: Grain | None = None


class QueryPlan(BaseModel):
    operation: Operation | None = None
    dataset: Literal["service_requests"] = "service_requests"
    metric: Metric | None = None
    filters: list[Filter] = []
    group_by: list[str] = []
    time_range: TimeRange | None = None
    rank_limit: int | None = None
    rank_direction: Literal["asc", "desc"] | None = None
    compare_targets: list[list[Filter]] | None = None
    sufficiency: Literal["answerable", "abstain"] = "answerable"
    abstain_reason: str | None = None

    @field_validator("group_by")
    @classmethod
    def group_by_is_known(cls, v: list[str]) -> list[str]:
        unknown = [f for f in v if f not in KNOWN_COLUMNS]
        if unknown:
            raise ValueError(f"Unknown group_by field(s) {unknown}; must be in {sorted(KNOWN_COLUMNS)}")
        return v

    @model_validator(mode="after")
    def check_consistency(self) -> "QueryPlan":
        if self.sufficiency == "abstain":
            if not self.abstain_reason:
                raise ValueError("abstain_reason is required when sufficiency == 'abstain'")
            return self

        # answerable plans must actually be executable
        if self.operation is None:
            raise ValueError("operation is required when sufficiency == 'answerable'")
        if self.operation not in ("compare", "lookup") and self.metric is None:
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
        return self

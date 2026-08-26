"""Retrieval pipeline tests against a tiny synthetic corpus. Uses real local models
(sentence-transformers + cross-encoder, no network after first cache) -- not marked `llm` since it
doesn't touch Groq, but slower than the pure-SQL tests due to model loading."""

from datetime import datetime

import duckdb
import pytest

from boston_query.schema import Filter, QueryPlan
from boston_query.retrieval import EMBEDDING_MODEL_NAME, build_index, search

FIXTURE_ROWS = [
    # (permitnumber, worktype, permittypedescr, comments, declared_valuation, issued_date, city)
    ("P1", "EXTREN", "Long Form/Alteration Permit", "Build a new rear roof deck with spiral staircase access.", 40000.0, datetime(2023, 3, 1), "Dorchester"),
    ("P2", "PLUMBING", "Long Form/Alteration Permit", "Replace kitchen and bathroom plumbing fixtures throughout the unit.", 15000.0, datetime(2023, 4, 1), "Roxbury"),
    ("P3", "EXTREN", "Long Form/Alteration Permit", "Install exterior ADA accessible ramp and widen doorways for wheelchair access.", 25000.0, datetime(2023, 5, 1), "Dorchester"),
    ("P4", "INTREN", "Amendment to a Long Form", "Amend prior permit to add a second roof deck on the garage structure.", 8000.0, datetime(2023, 6, 1), "Roxbury"),
    ("P5", "ELECTRICAL", "Electrical Permit", "Panel upgrade to 200 amp service.", 5000.0, datetime(2023, 2, 1), "Dorchester"),  # NOT in RAG_PERMIT_TYPES
]


@pytest.fixture(scope="module")
def index_path(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("retrieval")
    permits_parquet = tmp_dir / "mini_permits.parquet"
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE t (permitnumber VARCHAR, worktype VARCHAR, permittypedescr VARCHAR, "
        "comments VARCHAR, declared_valuation DOUBLE, issued_date TIMESTAMP, city VARCHAR)"
    )
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?, ?)", FIXTURE_ROWS)
    con.execute(f"COPY t TO '{permits_parquet.as_posix()}' (FORMAT PARQUET)")
    con.close()

    index_db = tmp_dir / "test_index.duckdb"
    build_index(permits_parquet=permits_parquet, index_db_path=index_db)
    return index_db


def test_index_excludes_non_rag_permit_types(index_path):
    con = duckdb.connect(str(index_path), read_only=True)
    ids = {r[0] for r in con.execute("SELECT permitnumber FROM permits_rag").fetchall()}
    con.close()
    assert ids == {"P1", "P2", "P3", "P4"}  # P5 (Electrical Permit) excluded


def test_search_ranks_relevant_result_first(index_path):
    plan = QueryPlan(dataset="building_permits", operation="search", search_query="wheelchair accessibility ramp", search_limit=2)
    ev = search(plan, index_db_path=index_path)
    top_ids = [row[0] for row in ev.rows]
    assert top_ids[0] == "P3"


def test_search_finds_roof_deck_across_permit_and_amendment(index_path):
    plan = QueryPlan(dataset="building_permits", operation="search", search_query="roof deck", search_limit=4)
    ev = search(plan, index_db_path=index_path)
    top_ids = {row[0] for row in ev.rows}
    assert {"P1", "P4"} <= top_ids


def test_search_respects_structured_filter(index_path):
    # Only P2 and P4 are Roxbury; P1 is also about a roof deck but is Dorchester, so it must be
    # excluded even though it would otherwise be the top hit for this query.
    plan = QueryPlan(
        dataset="building_permits",
        operation="search",
        search_query="roof deck",
        filters=[Filter(field="city", op="eq", value="Roxbury")],
        search_limit=4,
    )
    ev = search(plan, index_db_path=index_path)
    ids = [row[0] for row in ev.rows]
    assert set(ids) == {"P2", "P4"}
    assert "P1" not in ids
    assert ids[0] == "P4"  # more relevant to "roof deck" than P2 (plumbing), ranked first


def test_search_relevance_score_present(index_path):
    plan = QueryPlan(dataset="building_permits", operation="search", search_query="plumbing fixtures", search_limit=1)
    ev = search(plan, index_db_path=index_path)
    d = dict(zip(ev.columns, ev.rows[0], strict=True))
    assert d["permitnumber"] == "P2"
    assert isinstance(d["relevance_score"], float)

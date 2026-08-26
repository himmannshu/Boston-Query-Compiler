"""Contextual retrieval over Building Permits' free-text `comments` field.

Pipeline: contextual BM25 (DuckDB's fts extension) + contextual dense embeddings
(sentence-transformers, local/CPU, zero API cost) + Reciprocal Rank Fusion + a cross-encoder
reranker over the fused top-K. "Contextual" here means each row's own structured fields
(permit type, work type, date, city, valuation) are template-prepended to its `comments` text
before indexing -- an adaptation of Anthropic's Contextual Retrieval technique (which uses an LLM
to summarize a chunk's place in a larger surrounding document) to a dataset shape where each row
*is* its own document, not a chunk of one: there's no larger document to summarize, so the row's
existing structured metadata serves as the context instead of an LLM-generated blurb. See
data/schema_notes.md for the corpus-size math behind this choice.

Only Building Permits' Long Form/Alteration permits (and their amendments) are indexed -- see
RAG_PERMIT_TYPES -- since routine permit types (electrical/plumbing/gas) have generic,
non-substantive comments not worth semantic search over. The full building_permits table (all
permit types) remains queryable via the ordinary SQL operations (count/rank/trend/lookup).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb

from .schema import QueryPlan
from .sql_templates import build_where_clause

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
DEFAULT_PERMITS_PARQUET = PROCESSED_DIR / "building_permits.parquet"
DEFAULT_INDEX_DB = PROCESSED_DIR / "permits_rag_index.duckdb"

RAG_PERMIT_TYPES = ("Long Form/Alteration Permit", "Amendment to a Long Form")
MIN_COMMENT_LENGTH = 20
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60
BM25_CANDIDATES = 30
DENSE_CANDIDATES = 30
RERANK_POOL_SIZE = 20


def _build_context_text(permittypedescr, worktype, issued_date, city, declared_valuation, comments) -> str:
    date_str = issued_date.strftime("%Y-%m-%d") if issued_date else "an unknown date"
    city_str = city or "Boston"
    val_str = f"${declared_valuation:,.0f}" if declared_valuation else "an unspecified valuation"
    return (
        f"{permittypedescr} ({worktype}) permit issued {date_str} in {city_str}, "
        f"declared valuation {val_str}. {comments}"
    )


def build_index(
    permits_parquet: Path = DEFAULT_PERMITS_PARQUET,
    index_db_path: Path = DEFAULT_INDEX_DB,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> Path:
    from sentence_transformers import SentenceTransformer

    if not permits_parquet.exists():
        raise FileNotFoundError(f"{permits_parquet} not found. Run data_prep first.")

    src = duckdb.connect()
    permit_types_sql = ", ".join(f"'{t}'" for t in RAG_PERMIT_TYPES)
    rows = src.sql(f"""
        SELECT permitnumber, worktype, permittypedescr, comments, declared_valuation, issued_date, city
        FROM read_parquet('{permits_parquet.as_posix()}')
        WHERE permittypedescr IN ({permit_types_sql})
          AND comments IS NOT NULL AND length(comments) > {MIN_COMMENT_LENGTH}
    """).fetchall()
    src.close()

    if not rows:
        raise RuntimeError("No rows matched the RAG corpus filter -- check RAG_PERMIT_TYPES against real data.")

    context_texts = [
        _build_context_text(permittypedescr, worktype, issued_date, city, declared_valuation, comments)
        for (_, worktype, permittypedescr, comments, declared_valuation, issued_date, city) in rows
    ]

    model = SentenceTransformer(model_name)
    embeddings = model.encode(context_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

    index_db_path.parent.mkdir(parents=True, exist_ok=True)
    index_db_path.unlink(missing_ok=True)
    con = duckdb.connect(str(index_db_path))
    con.execute("INSTALL fts; LOAD fts;")
    con.execute(f"""
        CREATE TABLE permits_rag (
            permitnumber VARCHAR,
            worktype VARCHAR,
            permittypedescr VARCHAR,
            comments VARCHAR,
            declared_valuation DOUBLE,
            issued_date TIMESTAMP,
            city VARCHAR,
            context_text VARCHAR,
            embedding FLOAT[{EMBEDDING_DIM}]
        )
    """)
    insert_rows = [
        (permitnumber, worktype, permittypedescr, comments, declared_valuation, issued_date, city, ctx, emb.tolist())
        for (permitnumber, worktype, permittypedescr, comments, declared_valuation, issued_date, city), ctx, emb
        in zip(rows, context_texts, embeddings, strict=True)
    ]
    con.executemany("INSERT INTO permits_rag VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", insert_rows)
    con.execute("PRAGMA create_fts_index('permits_rag', 'permitnumber', 'context_text', overwrite=1)")
    con.close()
    return index_db_path


@dataclass
class SearchEvidence:
    columns: list[str]
    rows: list[tuple]

    def as_dicts(self) -> list[dict]:
        return [dict(zip(self.columns, row, strict=True)) for row in self.rows]


def search(
    plan: QueryPlan,
    index_db_path: Path = DEFAULT_INDEX_DB,
    embed_model=None,
    cross_encoder=None,
) -> SearchEvidence:
    if not index_db_path.exists():
        raise FileNotFoundError(f"{index_db_path} not found. Run `python -m boston_query.retrieval` first.")

    if embed_model is None:
        from sentence_transformers import SentenceTransformer

        embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    con = duckdb.connect(str(index_db_path), read_only=True)
    con.execute("LOAD fts;")

    where_sql, params = build_where_clause(plan.filters, "building_permits", plan.time_range)

    bm25_sql = f"""
        SELECT permitnumber, bm25_score FROM (
            SELECT permitnumber, fts_main_permits_rag.match_bm25(permitnumber, $_query) AS bm25_score
            FROM permits_rag WHERE {where_sql}
        ) WHERE bm25_score IS NOT NULL ORDER BY bm25_score DESC LIMIT $_bm25_k
    """
    bm25_params = {**params, "_query": plan.search_query, "_bm25_k": BM25_CANDIDATES}
    bm25_ranked = [r[0] for r in con.execute(bm25_sql, bm25_params).fetchall()]

    query_embedding = embed_model.encode([plan.search_query], normalize_embeddings=True)[0].tolist()
    dense_sql = f"""
        SELECT permitnumber, array_cosine_similarity(embedding, $_qemb::FLOAT[{EMBEDDING_DIM}]) AS dense_score
        FROM permits_rag WHERE {where_sql} ORDER BY dense_score DESC LIMIT $_dense_k
    """
    dense_params = {**params, "_qemb": query_embedding, "_dense_k": DENSE_CANDIDATES}
    dense_ranked = [r[0] for r in con.execute(dense_sql, dense_params).fetchall()]

    rrf_scores: dict[str, float] = {}
    for ranked_list in (bm25_ranked, dense_ranked):
        for rank, permitnumber in enumerate(ranked_list, start=1):
            rrf_scores[permitnumber] = rrf_scores.get(permitnumber, 0.0) + 1.0 / (RRF_K + rank)

    if not rrf_scores:
        con.close()
        return SearchEvidence(
            columns=["permitnumber", "permittypedescr", "worktype", "city", "issued_date", "declared_valuation", "comments", "relevance_score"],
            rows=[],
        )

    pool = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:RERANK_POOL_SIZE]
    pool_ids = [p for p, _ in pool]

    detail_rows = con.execute(
        "SELECT permitnumber, permittypedescr, worktype, city, issued_date, declared_valuation, comments, context_text "
        "FROM permits_rag WHERE permitnumber IN (SELECT UNNEST($ids))",
        {"ids": pool_ids},
    ).fetchall()
    con.close()
    by_id = {r[0]: r for r in detail_rows}

    limit = plan.search_limit or 10
    if cross_encoder is None:
        from sentence_transformers import CrossEncoder

        cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
    pairs = [(plan.search_query, by_id[pid][7]) for pid in pool_ids if pid in by_id]
    rerank_scores = cross_encoder.predict(pairs) if pairs else []
    reranked = sorted(zip(pool_ids, rerank_scores, strict=True), key=lambda x: x[1], reverse=True)[:limit]

    columns = ["permitnumber", "permittypedescr", "worktype", "city", "issued_date", "declared_valuation", "comments", "relevance_score"]
    out_rows = [
        (*by_id[pid][:7], round(float(score), 4))
        for pid, score in reranked
        if pid in by_id
    ]
    return SearchEvidence(columns=columns, rows=out_rows)


if __name__ == "__main__":
    path = build_index()
    print(f"Wrote {path}")

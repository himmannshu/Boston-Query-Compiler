"""Two RAG baselines used only for the evaluation benchmark (benchmark.py) -- NOT part of the
Query Compiler's answer path. Both skip SQL entirely: retrieve rows, hand them to an LLM, ask it
to answer directly. This is deliberate -- the whole point of the benchmark is to show what happens
when a system answers from retrieved rows instead of compiling to a deterministic computation.

- naive dense RAG: bare field-dump text per row (no narrative context), dense embeddings only,
  top-K by cosine similarity.
- contextual hybrid RAG: the same per-row narrative-context template style used in retrieval.py
  (structured fields prepended to give each row standalone context), BM25 (DuckDB fts) + dense
  embeddings + Reciprocal Rank Fusion + cross-encoder rerank -- i.e. CLAUDE.md's "contextual BM25 +
  contextual dense embeddings + RRF + reranker" description, generalized from retrieval.py's
  Building Permits-only corpus to all three full datasets.

Corpus: every row (2022-2024) from all three processed datasets, ~1.01M rows total. See
data/schema_notes.md for the build-time measurements that motivated using pyarrow for bulk loads
instead of row-by-row executemany.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pyarrow as pa

from . import config
from .executor import DEFAULT_PARQUET_PATHS
from .groq_utils import call_with_retry
from .retrieval import CROSS_ENCODER_MODEL_NAME, EMBEDDING_DIM, EMBEDDING_MODEL_NAME, RRF_K

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
DEFAULT_BASELINE_INDEX_DB = PROCESSED_DIR / "baseline_rag_index.duckdb"

# Separate model/quota from both the compiler's synthesizer (gpt-oss-20b) and the benchmark
# judge (gpt-oss-120b) -- the two baselines' answer generation is a heavy consumer (called once
# per system per question), and sharing a pool with either of those routinely exhausted Groq's
# free-tier daily quota mid-benchmark-run. Emits inline <think>...</think> reasoning in its
# content (unlike gpt-oss, which separates reasoning into its own field), stripped in
# answer_via_retrieval below.
BASELINE_ANSWER_MODEL = "qwen/qwen3.6-27b"
_THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)

EMBED_BATCH_SIZE = 256
DENSE_TOP_K = 20
BM25_TOP_K = 30
RERANK_POOL_SIZE = 30
FINAL_TOP_K = 20

# Rows per encode+insert chunk during index build. Kept small deliberately: this machine has
# 8GB total RAM (often under real pressure from other running apps), and encoding+inserting the
# full ~887k-row service_requests corpus in one shot (esp. converting the embeddings array to a
# Python list via .tolist()) was measured to blow past available memory into swap thrashing --
# the process ran ~4 hours wall-clock for ~7 minutes of actual CPU time before it was killed.
# Chunking bounds peak memory to ~this many rows' worth of text + embeddings at a time.
BUILD_CHUNK_SIZE = 4000


def _fmt(v) -> str:
    return "unknown" if v is None else str(v)


def _serialize_naive(dataset: str, row: dict) -> str:
    """Bare field-dump -- deliberately uncurated, no narrative, no added context."""
    return ", ".join(f"{k}: {_fmt(v)}" for k, v in row.items())


def _serialize_contextual(dataset: str, row: dict) -> str:
    """Narrative sentence per row, same spirit as retrieval.py's building-permits template."""
    if dataset == "service_requests":
        closed = f", closed {row['closed_dt']}" if row.get("closed_dt") else ", still open"
        return (
            f"311 service request: {row['reason']} ({row['type']}), subject {row['subject']}. "
            f"Filed in {_fmt(row.get('neighborhood'))}, opened {row['open_dt']}{closed}, "
            f"status {row['case_status']}. Location: {_fmt(row.get('location'))}."
        )
    if dataset == "vision_zero_crashes":
        street = f" on {row['street']}" if row.get("street") else ""
        return (
            f"Vision Zero crash: a {row['mode_type']}-involved incident at a "
            f"{row['location_type']}{street}, occurred {row['dispatch_ts']}."
        )
    if dataset == "building_permits":
        val = f"${row['declared_valuation']:,.0f}" if row.get("declared_valuation") else "an unspecified valuation"
        return (
            f"{row['permittypedescr']} ({row['worktype']}) permit issued {row['issued_date']} "
            f"in {_fmt(row.get('city'))}, declared valuation {val}. {_fmt(row.get('comments'))}"
        )
    raise ValueError(f"Unknown dataset {dataset!r}")


def _row_count(dataset: str) -> int:
    con = duckdb.connect()
    path = DEFAULT_PARQUET_PATHS[dataset]
    total = con.sql(f"SELECT COUNT(*) FROM '{path.as_posix()}'").fetchone()[0]
    con.close()
    return total


def _load_row_chunk(dataset: str, offset: int, limit: int) -> list[dict]:
    con = duckdb.connect()
    path = DEFAULT_PARQUET_PATHS[dataset]
    result = con.sql(f"SELECT * FROM '{path.as_posix()}' LIMIT {limit} OFFSET {offset}")
    columns = [d[0] for d in result.description]
    rows = [dict(zip(columns, r, strict=True)) for r in result.fetchall()]
    con.close()
    return rows


def build_indices(index_db_path: Path = DEFAULT_BASELINE_INDEX_DB, model_name: str = EMBEDDING_MODEL_NAME) -> Path:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    index_db_path.parent.mkdir(parents=True, exist_ok=True)
    index_db_path.unlink(missing_ok=True)
    con = duckdb.connect(str(index_db_path))
    con.execute("INSTALL fts; LOAD fts;")
    con.execute(f"""
        CREATE TABLE naive_corpus (
            row_id BIGINT, dataset VARCHAR, source_id VARCHAR, text VARCHAR, embedding FLOAT[{EMBEDDING_DIM}]
        )
    """)
    con.execute(f"""
        CREATE TABLE contextual_corpus (
            row_id BIGINT, dataset VARCHAR, source_id VARCHAR, text VARCHAR, embedding FLOAT[{EMBEDDING_DIM}]
        )
    """)

    row_id = 0
    id_columns = {"service_requests": "case_enquiry_id", "vision_zero_crashes": "crash_id", "building_permits": "permitnumber"}

    for dataset in ("service_requests", "vision_zero_crashes", "building_permits"):
        id_col = id_columns[dataset]
        total = _row_count(dataset)
        dataset_row_id = row_id

        for corpus_table, serialize in (("naive_corpus", _serialize_naive), ("contextual_corpus", _serialize_contextual)):
            offset = 0
            while offset < total:
                rows = _load_row_chunk(dataset, offset, BUILD_CHUNK_SIZE)
                texts = [serialize(dataset, r) for r in rows]
                embeddings = model.encode(
                    texts, batch_size=EMBED_BATCH_SIZE, show_progress_bar=False, normalize_embeddings=True
                ).astype("float32")
                row_ids = list(range(dataset_row_id + offset, dataset_row_id + offset + len(rows)))
                source_ids = [str(r[id_col]) for r in rows]
                arrow_tbl = pa.table({
                    "row_id": pa.array(row_ids, type=pa.int64()),
                    "dataset": pa.array([dataset] * len(rows), type=pa.string()),
                    "source_id": pa.array(source_ids, type=pa.string()),
                    "text": pa.array(texts, type=pa.string()),
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        pa.array(embeddings.reshape(-1), type=pa.float32()), EMBEDDING_DIM
                    ),
                })
                con.execute(f"INSERT INTO {corpus_table} SELECT * FROM arrow_tbl")
                offset += len(rows)
                print(f"  {dataset}/{corpus_table}: {offset}/{total} rows indexed", flush=True)

        row_id += total

    con.execute("PRAGMA create_fts_index('contextual_corpus', 'row_id', 'text', overwrite=1)")
    con.close()
    return index_db_path


def naive_search(query: str, index_db_path: Path = DEFAULT_BASELINE_INDEX_DB, top_k: int = DENSE_TOP_K, embed_model=None) -> list[dict]:
    if embed_model is None:
        from sentence_transformers import SentenceTransformer

        embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    query_embedding = embed_model.encode([query], normalize_embeddings=True)[0].tolist()

    con = duckdb.connect(str(index_db_path), read_only=True)
    rows = con.execute(
        f"SELECT dataset, source_id, text, array_cosine_similarity(embedding, $q::FLOAT[{EMBEDDING_DIM}]) AS score "
        "FROM naive_corpus ORDER BY score DESC LIMIT $k",
        {"q": query_embedding, "k": top_k},
    ).fetchall()
    con.close()
    return [{"dataset": d, "source_id": s, "text": t, "score": sc} for d, s, t, sc in rows]


def contextual_search(
    query: str,
    index_db_path: Path = DEFAULT_BASELINE_INDEX_DB,
    top_k: int = FINAL_TOP_K,
    embed_model=None,
    cross_encoder=None,
) -> list[dict]:
    if embed_model is None:
        from sentence_transformers import SentenceTransformer

        embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    con = duckdb.connect(str(index_db_path), read_only=True)
    con.execute("LOAD fts;")

    bm25_rows = con.execute(
        "SELECT row_id, bm25_score FROM ("
        "  SELECT row_id, fts_main_contextual_corpus.match_bm25(row_id, $q) AS bm25_score FROM contextual_corpus"
        ") WHERE bm25_score IS NOT NULL ORDER BY bm25_score DESC LIMIT $k",
        {"q": query, "k": BM25_TOP_K},
    ).fetchall()
    bm25_ranked = [r[0] for r in bm25_rows]

    query_embedding = embed_model.encode([query], normalize_embeddings=True)[0].tolist()
    dense_rows = con.execute(
        f"SELECT row_id, array_cosine_similarity(embedding, $q::FLOAT[{EMBEDDING_DIM}]) AS score "
        "FROM contextual_corpus ORDER BY score DESC LIMIT $k",
        {"q": query_embedding, "k": BM25_TOP_K},
    ).fetchall()
    dense_ranked = [r[0] for r in dense_rows]

    rrf_scores: dict[int, float] = {}
    for ranked_list in (bm25_ranked, dense_ranked):
        for rank, rid in enumerate(ranked_list, start=1):
            rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (RRF_K + rank)

    if not rrf_scores:
        con.close()
        return []

    pool = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:RERANK_POOL_SIZE]
    pool_ids = [rid for rid, _ in pool]
    detail_rows = con.execute(
        "SELECT row_id, dataset, source_id, text FROM contextual_corpus WHERE row_id IN (SELECT UNNEST($ids))",
        {"ids": pool_ids},
    ).fetchall()
    con.close()
    by_id = {r[0]: r for r in detail_rows}

    if cross_encoder is None:
        from sentence_transformers import CrossEncoder

        cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
    pairs = [(query, by_id[rid][3]) for rid in pool_ids if rid in by_id]
    rerank_scores = cross_encoder.predict(pairs) if pairs else []
    reranked = sorted(zip(pool_ids, rerank_scores, strict=True), key=lambda x: x[1], reverse=True)[:top_k]

    return [
        {"dataset": by_id[rid][1], "source_id": by_id[rid][2], "text": by_id[rid][3], "score": float(score)}
        for rid, score in reranked
        if rid in by_id
    ]


ANSWER_SYSTEM_PROMPT = """You are answering a question about Boston city data using ONLY the
retrieved records below. You were NOT given access to run any computation, SQL query, or
aggregation over the full dataset -- you must reason directly from these {n} retrieved records,
which are a small sample of a much larger dataset and may not be complete or representative.

If you can determine a clear answer (e.g. a specific count, comparison, or fact) from these
records alone, state it. If the records don't obviously contain enough information to answer
confidently (e.g. because you'd need to count across the full dataset, not just these {n}
records), say so explicitly rather than guessing or extrapolating."""


def answer_via_retrieval(question: str, retrieved: list[dict], model: str | None = None, client=None) -> str:
    from groq import Groq

    client = client or Groq(api_key=config.GROQ_API_KEY)
    records_block = "\n".join(f"- [{r['dataset']}/{r['source_id']}] {r['text']}" for r in retrieved)
    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT.format(n=len(retrieved))},
        {"role": "user", "content": f"Question: {question}\n\nRetrieved records:\n{records_block}"},
    ]
    response = call_with_retry(
        client.chat.completions.create,
        model=model or BASELINE_ANSWER_MODEL,
        messages=messages,
        temperature=0,
    )
    content = response.choices[0].message.content
    return _THINK_TAG_PATTERN.sub("", content).strip()


if __name__ == "__main__":
    path = build_indices()
    print(f"Wrote {path}")

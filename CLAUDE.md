# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

The hackathon has passed; this is now being built as a personal/learning project, scoped down from
the full vision below. Current reality: **all 3 datasets (311, Vision Zero, Building Permits) are
in**, with SQL-templated operations (lookup/count/rank/trend/compare) over all three,
`cross_dataset` proximity+time joins between any pair, and a working **contextual retrieval**
pipeline (BM25 + local embeddings + RRF + reranker) over Building Permits' free text. **CLI only**
(no web frontend), and **Groq's free API tier** for the planner/synthesizer LLM calls plus
**local, zero-cost sentence-transformers models** for retrieval (no API spend anywhere, no local
LLM *generation* — the laptop this is built on can't run that well, but local embedding/reranking
models are lightweight enough to run fine). The 3-way RAG-comparison evaluation benchmark is now
built and has real (subset) results — see Phase 4 below. Conflict detection is still not built.
Cross-dataset joins are direct lat/lon-
proximity + time-window matches between individual records (haversine distance in SQL, no GIS
extension) — there is deliberately no neighborhood-boundary polygon dataset, so Vision Zero
crashes cannot be aggregated by neighborhood (only service_requests/building_permits can, and each
uses a DIFFERENT neighborhood taxonomy — see `data/schema_notes.md`'s mismatch table). See
`.claude/plans/` history or ask for the current build plan for full scope and milestones. The rest
of this document describes the **full, longer-term vision** — treat the above as the current
reality until this note says otherwise.

### Setup / commands

```
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# One-time data acquisition (downloads ~530MB of 311 CSVs to data/raw/, gitignored):
curl -sL -o data/raw/311_2022.csv "https://data.boston.gov/dataset/8048697b-ad64-4bfc-b090-ee00169f2323/resource/81a7b022-f8fc-4da5-80e4-b160058ca207/download/lagan_311_open_data_2022_rvsd.csv"
curl -sL -o data/raw/311_2023.csv "https://data.boston.gov/dataset/8048697b-ad64-4bfc-b090-ee00169f2323/resource/e6013a93-1321-4f2a-bf91-8d8a02f1e62f/download/lagan_311_open_data_2023_rvsd.csv"
curl -sL -o data/raw/311_2024.csv "https://data.boston.gov/dataset/8048697b-ad64-4bfc-b090-ee00169f2323/resource/dff4d804-5031-443a-8409-8344efd0e5c8/download/lagan_311_open_data_2024_rvsd.csv"
curl -sL -o data/raw/vision_zero_crashes.csv "https://data.boston.gov/dataset/7b29c1b2-7ec2-4023-8292-c24f5d8f0905/resource/e4bfe397-6bfc-49c5-9367-c879fac7401d/download/tmpo50ge3my.csv"
curl -sL -o data/raw/building_permits.csv "https://data.boston.gov/dataset/cd1ec3ff-6ebf-4a65-af68-8329eceab740/resource/6ddcd912-32a0-43df-9908-63574f8c7e77/download/tmpgenxpedd.csv"
python3 -m boston_query.data_prep   # builds data/processed/{service_requests,vision_zero_crashes,building_permits}.parquet
python3 -m boston_query.retrieval   # builds data/processed/permits_rag_index.duckdb (embeddings + FTS, ~20s)

cp .env.example .env   # then fill in GROQ_API_KEY (free tier: https://console.groq.com)

pytest                 # fast tests, no Groq calls (local retrieval models run, no network after first cache)
pytest -m llm           # planner accuracy eval against examples/questions.yaml, needs GROQ_API_KEY
boston-query "how many potholes were reported in Dorchester in 2023?"
boston-query "find building permits involving accessibility upgrades"

python3 -m boston_query.baseline_rag   # builds data/processed/baseline_rag_index.duckdb (~5.4GB, ~2M row-encodes; a few hours on an 8GB machine)
python3 -m boston_query.benchmark      # 3-way eval (query_compiler vs naive_rag vs contextual_rag), checkpointed + resumable
```

### Status: 311 + Vision Zero + Building Permits + contextual RAG + evaluation benchmark all complete

**311-only MVP (M1–M7)**: data acquisition/schema inspection, hand-worked example questions, the
QueryPlan schema + SQL template layer, the Groq planner, the synthesizer with a numeric-fidelity
guard, and the CLI (`boston-query "..."`, plus `--plan-file`/`--json`/`--model`) — all done and
verified against the real 2022–2024 dataset (887,478 rows).

**Phase 2 (Vision Zero + cross_dataset)**: added the Vision Zero Crash Records dataset
(10,293 rows) as a second, independently-schemaed dataset. Extended `schema.py`/`sql_templates.py`
to be dataset-aware (per-dataset column whitelists, date/lat-lon/ID column lookups) and added the
`cross_dataset` operation: a lat/lon-proximity (haversine, computed in SQL, no GIS extension) +
time-window join between individual records. Added a bounding-box pre-filter after measuring the
naive join take **17+ minutes** unfiltered — down to **8.86s** unfiltered / **~0.06s** realistically
filtered (see schema_notes.md's performance section).

**Phase 3 (Building Permits + contextual RAG)**: added Building Permits as a third dataset
(115,811 rows, 2022–2024) — a third, independently-formatted neighborhood taxonomy (`city`, e.g.
"Boston/Back Bay" vs. service_requests' "Back Bay"). Because `schema.py`/`sql_templates.py` were
already fully generic per-dataset, `cross_dataset` worked between service_requests and
building_permits with zero new code (verified: 9.3s unfiltered, 0.05s filtered). Added `avg_valuation`
as a building_permits-only metric. Built a contextual retrieval pipeline (`retrieval.py`) over the
`comments` free-text field: BM25 via DuckDB's `fts` extension + dense embeddings
(`sentence-transformers/all-MiniLM-L6-v2`, local/CPU) + Reciprocal Rank Fusion + a cross-encoder
reranker, all zero-cost/local. "Contextual" here means each row's own structured fields (permit
type, date, city, valuation) are template-prepended to its comments before indexing — an adapted,
non-LLM version of Anthropic's Contextual Retrieval technique, a deliberate choice after costing
out that real LLM-per-row contextualization over the ~9k-row RAG corpus wasn't worth the build
time (see schema_notes.md). Added the `search` operation to QueryPlan. Also fixed a real
correctness bug found along the way: the synthesizer's numeric-fidelity guard only recognized
int/float-typed evidence values, so it incorrectly rejected any prose mentioning a number that
only appeared inside a date/string field (e.g. a year from an `issued_date`) — this silently
broke `lookup`/`search`-type answers before the fix. Also fixed a Rich console bug where
LLM-generated text containing `[...]` (e.g. the fidelity guard's fallback JSON) was being
parsed as (invalid) markup and rendered as nothing.

**Phase 4 (3-way evaluation benchmark)**: added `baseline_rag.py` (full-corpus naive dense RAG and
contextual hybrid RAG baselines, generalizing `retrieval.py`'s BM25+dense+RRF+rerank pipeline from
Building Permits' comments field to all three datasets, ~1.01M rows total in
`data/processed/baseline_rag_index.duckdb`, ~5.4GB) and `benchmark.py` (LLM-judged 3-way
comparison: `query_compiler` vs. `naive_rag` vs. `contextual_rag` over `examples/questions.yaml`).

Building the full-corpus baseline index first surfaced a real memory bug: the original
`build_indices()` loaded an entire dataset's rows into memory and converted the full embeddings
array to a Python list via `.tolist()` before writing anything — on this 8GB machine that thrashed
swap badly enough that a build ran ~4 hours wall-clock for ~7 minutes of actual CPU time before
being killed. Fixed by rewriting it to encode and insert in small bounded chunks
(`BUILD_CHUNK_SIZE=4000`) using pyarrow's `FixedSizeListArray` directly from the numpy array,
keeping peak memory flat regardless of dataset size — the real (fixed) build then ran to
completion in a few hours, correctly, with a small stable memory footprint.

Running the actual benchmark then surfaced Groq free-tier rate-limit gaps: a retry-after regex
that only matched simple `"Xs"` waits and silently failed to retry on the longer `"YmX.Zs"` format
used for daily (not just per-minute) quota errors, and too much call volume concentrated on one
model — `gpt-oss-20b` alone was being asked to do 4–6 calls per question across three different
roles (compiler's synthesizer, both baselines' answer generation, the judge), exhausting its
200k-tokens/day free-tier cap well before a 37-question run could finish (worsened by this
session's own heavy interactive testing eating into the same shared daily pool beforehand). Fixed
via a shared `groq_utils.call_with_retry` (parses both wait formats, used by planner/synthesizer/
baseline_rag/benchmark), spreading load across three separate model quotas (`gpt-oss-20b` for the
compiler's real synthesizer, `gpt-oss-120b` for planner+judge, `qwen/qwen3.6-27b` /
`qwen/qwen3.8-27b` for the two baselines' answer generation and, as a today-only override, the
benchmark's compiler-synthesis calls), and checkpointing every judged result to
`data/processed/benchmark_results.json` immediately so an interrupted run can resume without
re-spending quota on already-graded questions.

Even with all three quotas spread, a full 37-question run still proved too slow for one sitting
under free-tier limits (an artifact of this session's cumulative usage, not a per-request cap), so
the first real numbers are from a **15-question category-representative subset** (4 count, 4 rank,
1 trend, 1 compare, 1 lookup, 1 cross_dataset, 1 search, 2 abstain — via `run_benchmark(indices=...)`)
rather than the full 37:

| System | answer_accuracy | numeric_accuracy | abstention_rate | citation_hallucination_rate |
|---|---|---|---|---|
| `query_compiler` | **86.7%** | **83.3%** | 13.3% | n/a (guarded structurally) |
| `naive_rag` | 20.0% | 0.0% | 46.7% | 0.0% |
| `contextual_rag` | 20.0% | 0.0% | 53.3% | 0.0% |

This is the thesis made measurable: on the 12 questions in this subset requiring real computation
(count/rank/trend/compare), the query compiler got 83.3% right while **both RAG baselines got
0%** — not because they hallucinated wrong numbers (citation hallucination is 0% for both), but
because a handful of retrieved rows genuinely can't answer "how many X" over an 887k-row dataset,
so they mostly abstained instead (47–53% of the time) rather than guessing. A full 37-question run
is still pending a quota-fresh session; the harness is resumable so it can pick up cleanly whenever
run again.

`examples/questions.yaml`: 29 SQL-answerable + 2 search + 6 abstain (37 non-deferred). Offline
test suite: 59 tests, zero Groq calls (retrieval tests use local models, no network after first
cache). Live eval (`pytest -m llm`): **27/27 (100%) before hitting Groq's free-tier 200k
tokens/day limit mid-run** (an artifact of this session's heavy interactive testing, not a
per-request cap) — every question through building_permits/search passed before the cutoff; the
remaining ~11 items (already individually spot-checked live via the CLI, all correct) need a
full formal re-run once the daily quota resets to confirm as a clean single-run number.

Current model defaults (`src/boston_query/config.py`): planner = `openai/gpt-oss-120b` (Groq's
free tier no longer serves Llama 3.3 70B as of this check — confirmed live via
`client.models.list()` — gpt-oss is also the model family with constrained-decoding JSON support
on Groq), synthesizer = `openai/gpt-oss-20b`. Override either via `--model` or the
`BOSTON_QUERY_PLANNER_MODEL`/`BOSTON_QUERY_SYNTHESIZER_MODEL` env vars.

Not yet built: conflict detection (the evidence-ledger / disagreeing-sources design described
later in this document). The 3-way RAG-comparison evaluation benchmark is built and has real
15-question subset results (see Phase 4 above); a full 37-question run is still pending a
quota-fresh session.

Confirmed schema for the 311 CSVs (columns, types, categorical value sets, known
`neighborhood`-field taxonomy inconsistencies) is documented in `data/schema_notes.md` — don't
assume column names beyond what's written there.

## What this is

Entry for **Track A of the "RAG the City" hackathon** (the-open-accelerator.com/hackathon/upcoming/RAGtheCityHack).
Working build window noted in the transcript: 10:45 AM – 3:15 PM (single hackathon day).

Project name: **Boston Query Compiler**.

### Thesis

Boston city data is fragmented across datasets that describe different dimensions of the same
city — resident reports, real-world incidents, physical development. Retrieval alone (even
Anthropic's Contextual Retrieval — contextual embeddings + contextual BM25 + reranking) cannot
answer most interesting questions about this data, because the organizers deliberately designed
Track A questions that require computation, joins, temporal reasoning, conflict resolution, and
knowing when the data doesn't support an answer.

The system therefore treats a user's question like a program to compile into an execution plan,
not a semantic-search query: an LLM planner classifies question intent and routes to the engine
suited to that intent, rather than routing everything through vector search.

## Architecture

```
User Question
     │
     ▼
Query Understanding (LLM planner) — classifies intent, does NOT answer directly
     │
     ┌───────────────┼────────────────┐
     ▼               ▼                ▼
  lookup          aggregation     relationship
  (retrieval)     temporal        multi-source
     │            geospatial          │
     ▼               │                ▼
Contextual RAG        ▼           join across datasets
BM25 + dense       DuckDB / SQL   (time + location as
+ reranker         (deterministic    universal join keys)
     │             calculation)      │
     └───────────────┼────────────────┘
                      ▼
                Evidence Layer → Conflict Check → Citation Verifier
                      ▼
                 LLM Synthesizer → Final Answer
```

Division of responsibility (do not blur these):
- **LLM planner**: understands the natural-language question, emits a structured query plan
  (JSON), never invents numbers.
- **DuckDB executor**: does all deterministic calculation — counts, aggregations, comparisons,
  joins — directly against CSV/Parquet, no database server needed.
- **Contextual RAG**: contextual BM25 + contextual dense embeddings + Reciprocal Rank Fusion +
  reranker, used only for genuinely unstructured/documentation-style questions (e.g. "what does
  Boston classify as X?").
- **LLM synthesizer**: turns computed evidence into prose. Never asked to do arithmetic itself —
  an LLM shown 20 retrieved rows out of an 80k-row dataset cannot reliably answer "how many X?"
  and will confidently hallucinate a count from what happened to be retrieved.

### Why not let the LLM write arbitrary SQL

Recommended for the hackathon: constrain the planner to emit a small typed **QueryPlan** schema
(`operation`, `dataset`, `metric`, `filters`, `group_by`, `time_range`) that Python translates into
known SQL templates — not free-form LLM-generated SQL. Free-form SQL generation risks the LLM
inventing columns and breaking the demo live. Loosen this only after the templated path works.

Initial operation set to support (deliberately small — sophistication should come from correct
routing, not from covering every possible question):
`lookup`, `count`, `rank`, `compare`, `trend`, `cross_dataset`.

### Evidence handling

- **Conflict detection**: when two sources disagree on a value (e.g. a budget CSV says $4.2M, a
  budget PDF says $3.65M), do not silently pick one. Surface both as an evidence ledger
  (`Claim → Evidence → Agreement → Confidence`) and report the conflict rather than resolving it
  silently.
- **Abstention**: when the available data doesn't support an answer (e.g. causal questions like
  "why did X happen?"), the system should say so rather than have the LLM invent an explanation.
  This "evidence sufficiency → abstain" behavior is treated as a first-class output type, not an
  error case.

## Datasets (planned)

Three datasets, phased:

1. **311 Service Requests** — primary/backbone dataset. Has dates, category/type, department,
   status, neighborhood, coordinates. Supports nearly every operation type. Use **2022–2024**
   deliberately — Boston migrated 311 to a new backend in October 2025, so 2025–26 schemas differ
   and would cost setup time better spent elsewhere.
2. **Vision Zero Crash Records** — second core dataset, spatial + temporal like 311 but a
   different signal (crashes requiring public-safety response vs. resident-reported complaints).
   Pairs with 311 for multi-source questions like "which neighborhoods have high traffic
   complaints but relatively few crashes?"
3. **Approved Building Permits** — stretch dataset. Structured fields (valuation, permit type,
   issue date, location) plus free-text project descriptions — this free text is the actual home
   for Contextual RAG in this project (e.g. finding permits "involving accessibility upgrades"
   requires reading descriptions, not just filtering `permit_type`).

`time` and `location` are the universal join keys across all three datasets — joins are spatial
(lat/lon proximity, e.g. "within 500m") and temporal, not the traditional `JOIN a ON a.id = b.id`.

Phase 1 (get working first): 311 + Vision Zero only, covering retrieval / analytics / temporal /
multi-source query classes. Add Building Permits afterward to unlock hybrid (structured + free
text) and spatiotemporal ("did complaints rise after a permit was issued nearby?") questions.

## Planned next step (from the design transcript)

Before writing implementation code: hand-write ~15–20 example questions spanning the three
datasets and manually work out the exact execution plan (which engine, which operations) each one
should compile to. This is meant to drive the QueryPlan schema design — do this before building
the planner/executor.

## Evaluation approach

The transcript's presentation plan is to benchmark 20–30 questions (categories: lookup / exact
entity / count / compare / temporal / cross-dataset / unanswerable) across three systems — naive
dense RAG, contextual hybrid RAG, and the full Query Compiler — and report answer accuracy,
numeric accuracy, citation accuracy, and abstention rate for each, to make the "retrieval alone
isn't the bottleneck" argument visible and measurable rather than asserted.

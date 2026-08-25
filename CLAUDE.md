# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

The hackathon has passed; this is now being built as a personal/learning project, scoped down to
an MVP before the full vision below: **311 Service Requests only, SQL path only** (no RAG, no
Vision Zero, no Building Permits yet), **CLI only** (no web frontend), and **Groq's free API tier**
for the planner/synthesizer LLM calls (no API spend, no local LLM inference — the laptop this is
built on can't run local inference well, though local embeddings would be fine CPU-wise whenever
the RAG phase starts). Conflict detection is dropped for now — it only makes sense once a second
source or free-text dataset exists to disagree with 311. See
`.claude/plans/` history or ask for the current build plan for full MVP scope and milestones.
The rest of this document describes the **full, longer-term vision** — treat 311-only/SQL-only/
CLI-only as the current reality until this note says otherwise.

### Setup / commands

```
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# One-time data acquisition (downloads ~530MB of 311 CSVs to data/raw/, gitignored):
curl -sL -o data/raw/311_2022.csv "https://data.boston.gov/dataset/8048697b-ad64-4bfc-b090-ee00169f2323/resource/81a7b022-f8fc-4da5-80e4-b160058ca207/download/lagan_311_open_data_2022_rvsd.csv"
curl -sL -o data/raw/311_2023.csv "https://data.boston.gov/dataset/8048697b-ad64-4bfc-b090-ee00169f2323/resource/e6013a93-1321-4f2a-bf91-8d8a02f1e62f/download/lagan_311_open_data_2023_rvsd.csv"
curl -sL -o data/raw/311_2024.csv "https://data.boston.gov/dataset/8048697b-ad64-4bfc-b090-ee00169f2323/resource/dff4d804-5031-443a-8409-8344efd0e5c8/download/lagan_311_open_data_2024_rvsd.csv"
python3 -m boston_query.data_prep   # builds data/processed/service_requests.parquet

cp .env.example .env   # then fill in GROQ_API_KEY (free tier: https://console.groq.com)

pytest                 # fast tests, no network/LLM calls
pytest -m llm           # planner accuracy eval against examples/questions.yaml, needs GROQ_API_KEY
boston-query "how many potholes were reported in Dorchester in 2023?"
```

### MVP status: complete (M1–M7)

All milestones from the build plan are done and verified against the real 2022–2024 dataset
(887,478 rows): data acquisition/schema inspection, the 21-question example set, the QueryPlan
schema + SQL template layer (31 offline tests passing), the Groq planner, the synthesizer with a
numeric-fidelity guard, and the CLI (`boston-query "..."`, plus `--plan-file`/`--json`/`--model`).

**M7 eval baseline** (`pytest -m llm`, live Groq calls against `examples/questions.yaml`):
**21/21 (100%) planner operation-match accuracy** — every answerable question got the right
`operation`, and every abstain example correctly triggered `sufficiency: abstain` (including the
causal "why" question and the "needs data we don't have" questions). Spot-checked synthesizer
output for `count`/`rank`/`trend`/`compare` — numbers matched evidence exactly in all cases.

Current model defaults (`src/boston_query/config.py`): planner = `openai/gpt-oss-120b` (Groq's
free tier no longer serves Llama 3.3 70B as of this check — confirmed live via
`client.models.list()` — gpt-oss is also the model family with constrained-decoding JSON support
on Groq), synthesizer = `openai/gpt-oss-20b`. Override either via `--model` or the
`BOSTON_QUERY_PLANNER_MODEL`/`BOSTON_QUERY_SYNTHESIZER_MODEL` env vars.

Not yet built (deferred, tracked in `examples/questions.yaml`'s `deferred` entries and the rest of
this document): Vision Zero, Building Permits, contextual RAG, cross-dataset joins, conflict
detection, the 3-way RAG-comparison benchmark.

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

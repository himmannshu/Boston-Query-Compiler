# 311 Service Requests — Confirmed Schema (2022–2024)

Source: Analyze Boston CKAN API, dataset `311-service-requests`
(https://data.boston.gov/dataset/311-service-requests). Per-year CSV resource URLs were resolved
via `https://data.boston.gov/api/3/action/package_show?id=311-service-requests` rather than
guessed — the download page has since added a "NEW SYSTEM" resource (Oct 2025 backend migration,
per CLAUDE.md) but the 2022/2023/2024 per-year CSVs are still the pre-migration legacy schema and
unaffected.

Downloaded: `data/raw/311_2022.csv`, `data/raw/311_2023.csv`, `data/raw/311_2024.csv`
(~272k / ~308k / ~307k rows respectively; combined 887,478 rows).

**Column list is byte-identical across all three years** — no reconciliation needed, no
year-over-year renames in this window.

## Columns (from `DESCRIBE`, DuckDB's `read_csv_auto`)

| column | type | notes |
|---|---|---|
| `case_enquiry_id` | BIGINT | primary key |
| `open_dt` | TIMESTAMP | range confirmed 2022-01-01 to 2024-12-31 |
| `sla_target_dt` | TIMESTAMP | SLA due date, not used in MVP |
| `closed_dt` | TIMESTAMP | NULL for still-open cases (85,099 of 887,478 rows, ~9.6%) |
| `on_time` | VARCHAR | `ONTIME` (708,446) / `OVERDUE` (179,032) — two values only |
| `case_status` | VARCHAR | `Closed` (802,381) / `Open` (85,097) — two values only |
| `closure_reason` | VARCHAR | free text, not used in MVP |
| `case_title` | VARCHAR | free text |
| `subject` | VARCHAR | **10 distinct values** — coarse department, e.g. `Public Works Department` (488k), `Transportation - Traffic Division` (230k), `Inspectional Services`, `Parks & Recreation Department`, `Animal Control`, etc. |
| `reason` | VARCHAR | **45 distinct values** — mid-grain category, e.g. `Pothole`, `Noise Disturbance`, `Street Lights`, `Sanitation`, `Graffiti`, `Recycling`, `Street Cleaning`, `Trees` |
| `type` | VARCHAR | **177 distinct values** — fine-grain, e.g. `Request for Pothole Repair`, `Street Light Outages`, `Missed Trash/Recycling/Yard Waste/Bulk Item`, `Rodent Activity` |
| `queue` | VARCHAR | internal routing queue, not used in MVP |
| `department` | VARCHAR | responsible dept code, not used in MVP |
| `submitted_photo` / `closed_photo` | VARCHAR | image URLs, not used |
| `location` | VARCHAR | free-text address string |
| `fire_district`, `pwd_district`, `city_council_district`, `police_district`, `neighborhood_services_district`, `ward`, `precinct` | various | administrative boundary fields, not used in MVP (neighborhood is the one used for `group_by`/filters) |
| `neighborhood` | VARCHAR | **see below — known inconsistent, use with care** |
| `location_street_name` | VARCHAR | free text |
| `location_zipcode` | VARCHAR | |
| `latitude` / `longitude` | DOUBLE | null rate ~0.39% (3,478 of 887,478 rows) |
| `geom_4326` | VARCHAR | WKT-ish geometry string, not used in MVP |
| `source` | VARCHAR | reporting channel (app/call/etc.), not used in MVP |

## `neighborhood` — confirmed values and caveats

Null rate: **0.70%** (6,186 of 887,478 rows) — acceptable to filter these out rather than handle
specially.

Distinct values (with combined 2022–2024 counts) are **not a clean, consistent taxonomy**:

```
Dorchester                                    127,466
Roxbury                                        77,831
South Boston / South Boston Waterfront         72,554
Allston / Brighton                             66,122
East Boston                                    60,597
South End                                      59,446
Jamaica Plain                                  52,022
Downtown / Financial District                  46,910
Back Bay                                       42,153
Greater Mattapan                               37,287
Hyde Park                                      34,647
Boston                                         33,428   <- generic catch-all, not a real neighborhood
Roslindale                                     31,962
West Roxbury                                   29,694
Beacon Hill                                    28,570
Charlestown                                    28,485
Mission Hill                                   16,624
Fenway / Kenmore / Audubon Circle / Longwood   16,433
South Boston                                    8,237   <- overlaps "South Boston / South Boston Waterfront"
(NULL)                                          6,186
Brighton                                        5,563   <- overlaps "Allston / Brighton"
Allston                                         3,168   <- overlaps "Allston / Brighton"
Mattapan                                        2,039   <- overlaps "Greater Mattapan"
Chestnut Hill                                      54
```

**Implication for the QueryPlan/planner**: `neighborhood` filters must use `eq` against one of
these exact 23 strings (whitelisted), not free-form neighborhood names — the planner's few-shot
examples and system prompt need the literal value list, since e.g. "Allston" and "Allston /
Brighton" are different values that don't merge automatically. This is exactly the kind of
messiness CLAUDE.md anticipated; there is no cross-source conflict here (single dataset), just
within-dataset taxonomy inconsistency — noted, not fixed, for the MVP (a `neighborhood` value
mapping/normalization table would be a reasonable follow-up, not attempted now).

## `reason` vs `type` — verified gotchas (do not assume the obvious-sounding `reason` value is right)

Spot-checked while building `examples/questions.yaml`. `reason` is not a reliable proxy for the
plain-English category name it resembles — always check the actual `reason`↔`type` mapping before
writing a filter, don't guess from the label:

- **"Pothole complaints"** → use `type = 'Request for Pothole Repair'` (35,444 rows total, files
  under `reason = 'Highway Maintenance'`), **not** `reason = 'Pothole'` (only 326 rows total,
  `type = 'BWSC Pothole'`, a narrow Boston Water & Sewer Commission-specific category that looks
  like the obvious match but isn't what most people mean).
- **"Rodent/rat complaints"** → `type = 'Rodent Activity'` files under `reason = 'Environmental
  Services'`, not `reason = 'Animal Issues'` (which covers `Animal Generic Request` and `Animal
  Noise Disturbances` instead).
- **Noise complaints are split across two different `reason` values**: `reason = 'Noise
  Disturbance'` covers `Loud Parties/Music/People` and `Automotive Noise Disturbance`;
  `reason = 'Generic Noise Disturbance'` (a separate, similarly-named reason) covers `Undefined
  Noise Disturbance`. Aircraft/animal/dumpster noise types fall under yet other reasons
  (`Animal Issues`, etc.) — a broad "noise complaints" question should filter on `type CONTAINS
  'Noise'` rather than a single `reason` value if it needs to be comprehensive.

**Implication for the planner prompt**: few-shot examples must show real, verified filter values
(pulled from this file / `examples/questions.yaml`), and the system prompt should warn against
inferring a `reason` value purely from how closely its name matches the question's wording.

## Metric support

- `count`: trivial, `COUNT(*)`.
- `avg_resolution_days`: `AVG(date_diff('day', open_dt, closed_dt))`, only meaningful filtered to
  `case_status = 'Closed'` (open cases have NULL `closed_dt`, which `AVG` will correctly ignore
  via NULL-skipping, but the metric is only interpretable for closed cases — planner/synthesizer
  should note this when the metric is used without an explicit status filter).

## Normalization applied in `data_prep.py`

- Union all three years (`UNION ALL BY NAME`, safe since columns are identical).
- No column renaming needed (already snake_case).
- Cast is already correct from `read_csv_auto` (`open_dt`/`closed_dt` as TIMESTAMP, `latitude`/
  `longitude` as DOUBLE) — no manual casting required.
- Write to `data/processed/service_requests.parquet`.

---

# Vision Zero Crash Records — Confirmed Schema (2022–2024)

Source: Analyze Boston CKAN API, dataset `vision-zero-crash-records`
(https://data.boston.gov/dataset/vision-zero-crash-records) — found via
`https://data.boston.gov/api/3/action/package_search?q=vision+zero`, one CSV resource (not
year-split like 311). "Contains records of the date, time, location, and type of crash for
incidents requiring public safety response which may involve injuries or fatalities... compiled
... from the City's Computer-Aided Dispatch (911) system." Note there is a *separate*
`vision-zero-fatality-records` dataset with severity/fatality detail — not used here; this crash
dataset alone has no injury/fatality/severity field.

Downloaded: `data/raw/vision_zero_crashes.csv` (44,344 rows, full history 2015–2026). Filtered to
**2022-01-01 through 2024-12-31 at data_prep time** (10,293 rows) to match the `service_requests`
window.

## Columns (from `DESCRIBE`, DuckDB's `read_csv_auto`)

| column | type | notes |
|---|---|---|
| `dispatch_ts` | TIMESTAMP WITH TIME ZONE (source) | **Cast to plain TIMESTAMP in data_prep** — this avoids needing the `pytz` package downstream and keeps it directly comparable to `service_requests.open_dt` for cross-dataset time-window joins. |
| `mode_type` | VARCHAR | exactly 3 values: `mv` (33,456 full-history), `ped` (6,900), `bike` (3,988) — motor vehicle / pedestrian / bicycle involved. 0% null. |
| `location_type` | VARCHAR | `Street` (21,180), `Intersection` (20,502), `Other` (2,662). |
| `street` | VARCHAR | free text, **52% null** — populated mainly for `location_type = 'Street'` rows, null for most `Intersection` rows (which use `xstreet1`/`xstreet2` instead, dropped in the MVP+Phase2 processed table). |
| `xstreet1` / `xstreet2` | VARCHAR | cross streets for intersection-type crashes — dropped, not used. |
| `x_cord` / `y_cord` | DOUBLE | Massachusetts State Plane coordinates — dropped, `lat`/`long` used instead. |
| `lat` / `long` | DOUBLE | **0% null** (unlike `service_requests.latitude`/`longitude`, this dataset has no missing coordinates). Note the column is `long`, not `longitude` — different name than `service_requests`. |

No `neighborhood` field and no stable row ID in the source — `data_prep.py` assigns a synthetic
`crash_id` (`row_number() OVER (ORDER BY dispatch_ts)`) so cross-dataset queries have something to
count/dedupe on, mirroring `service_requests.case_enquiry_id`.

## Cross-dataset column-name mismatches (important for the QueryPlan/planner)

The three processed tables do **not** share column names for the same concept — this is why
`schema.py`'s `KNOWN_COLUMNS` and `sql_templates.py`'s table metadata are keyed per-dataset, not a
single shared whitelist:

| concept | `service_requests` | `vision_zero_crashes` | `building_permits` |
|---|---|---|---|
| primary key | `case_enquiry_id` | `crash_id` (synthetic) | `permitnumber` |
| timestamp | `open_dt` | `dispatch_ts` | `issued_date` |
| latitude | `latitude` | `lat` | `y_latitude` |
| longitude | `longitude` | `long` | `x_longitude` |
| neighborhood | `neighborhood` | *(none)* | `city` (confusingly named — holds neighborhood names, not "Boston") |

**Neighborhood values are a THIRD, differently-formatted taxonomy in `building_permits.city`** —
confirmed while building the RAG examples: `service_requests.neighborhood` has `"Back Bay"`, but
`building_permits.city` has `"Boston/Back Bay"` for the same neighborhood (also seen: plain
`"Boston"` vs `"BOSTON"` case variants, trailing-slash variants like `"South Boston/"`). Never
assume a neighborhood string from one dataset is valid in another — the planner's few-shot
examples and prompt must show the real value for whichever dataset is being filtered.
`vision_zero_crashes` still has no neighborhood-equivalent field at all.

## Cross-dataset join performance — bounding-box pre-filter required

`cross_dataset` (in `sql_templates.py`'s `build_cross_dataset`) is a correlated `EXISTS` subquery
computing a haversine distance per candidate pair, no spatial extension/index (deliberate choice,
see CLAUDE.md). **Measured:** an unfiltered cross_dataset query (~300k `service_requests` rows x
~10k `vision_zero_crashes` rows in the 2023 window) took **17+ minutes** with only the raw
haversine check. Adding a cheap lat/lon bounding-box range filter *before* the trig math (pruning
candidates so haversine only runs on pairs that are already plausibly close) brought the same
query down to **8.86 seconds** — real questions are additionally always further filtered (by
neighborhood/type/date), which is faster still (a realistic filtered cross_dataset query runs in
~0.06s). The box uses `cos(43°)` rather than Boston's actual ~42.3° latitude specifically to stay
a conservative superset (never excludes a true match, may include a few extra haversine checks at
the margin) — see the `_METERS_PER_DEGREE_LON_AT_BOSTON_LATITUDE` comment in `sql_templates.py`.

## Normalization applied in `data_prep.py`

- Filter to `dispatch_ts` between 2022-01-01 and 2024-12-31.
- Cast `dispatch_ts` from TIMESTAMPTZ to plain TIMESTAMP.
- Assign synthetic `crash_id` via `row_number()`.
- Drop `xstreet1`, `xstreet2`, `x_cord`, `y_cord` (not used).
- Write to `data/processed/vision_zero_crashes.parquet`.

---

# Approved Building Permits — Confirmed Schema (2022–2024)

Source: Analyze Boston CKAN API, dataset `approved-building-permits`
(https://data.boston.gov/dataset/approved-building-permits), one CSV resource (not year-split).

Downloaded: `data/raw/building_permits.csv` (661,051 rows full history, 2006–2026; 237MB).
Filtered to **2022-01-01 through 2024-12-31 at data_prep time** → **115,811 rows**.

## Columns kept (from `DESCRIBE`, confirmed against real data)

| column | type | notes |
|---|---|---|
| `permitnumber` | VARCHAR | primary key |
| `worktype` | VARCHAR | 76 distinct values, terse codes (`ELECTRICAL`, `PLUMBING`, `INTREN`, `EXTREN`, `FA`, `ROOF`, ...) |
| `permittypedescr` | VARCHAR | 13 distinct values — the real permit-category field (`Short Form Bldg Permit`, `Electrical Permit`, `Long Form/Alteration Permit`, `Amendment to a Long Form`, `Certificate of Occupancy`, ...) |
| `comments` | VARCHAR | **the real free-text field** — 99.94% non-null, 93% >20 chars in the 2022-2024 window, genuine natural-language project narratives (see below). **`description` was dropped** — confirmed to be a coarse ~44-value categorical (`Electrical`, `Renovations - Interior NSC`, `Interior/Exterior Work`, ...), essentially a near-duplicate of `permittypedescr`, NOT free text, despite what the name suggests. Don't assume a field named "description" is prose without checking. |
| `declared_valuation` | DOUBLE (cast from `"$36,500.00"`-style VARCHAR) | `replace($, '') → replace(,, '') → CAST AS DOUBLE` in data_prep |
| `issued_date` | TIMESTAMP (cast from TIMESTAMPTZ, same reasoning as vision_zero_crashes' dispatch_ts) | |
| `status` | VARCHAR | `Open` (377,749 full-history) / `Closed` (283,297) / `Issued` (3) / `Stop Work` (2) |
| `occupancytype` | VARCHAR | 21 distinct values |
| `sq_feet` | DOUBLE | |
| `address` / `city` / `zip` | VARCHAR | `city` is the neighborhood-equivalent field — see the cross-dataset mismatch table above |
| `y_latitude` / `x_longitude` | DOUBLE | 1.5% null in the 2022-2024 window (unlike vision_zero_crashes' 0% and service_requests' 0.39%) |

Dropped (not used in this build): `case_title`-equivalent `description` (see above), `comments`'
sibling `applicant` (no contractor/applicant field kept — a "which contractor..." question is a
legitimate abstain case, same shape as service_requests' missing contractor field), `total_fees`,
`property_id`, `parcel_id`, `gpsx`/`gpsy` (redundant with y_latitude/x_longitude), `state`,
`expiration_date`.

## Contextual RAG corpus scoping

Real data check before building the retrieval index: **~108k of the 115,811 2022-2024 rows** have
`comments` >20 chars, but most of that volume is routine, non-substantive permits (electrical,
plumbing, gas — e.g. `"furnace replacement OXBOXJ801V100"`) not worth semantic search over.
Narrowing to `permittypedescr IN ('Long Form/Alteration Permit', 'Amendment to a Long Form')`
(substantive renovation/construction/amendment projects — the kind of work someone would actually
search "accessibility upgrades" or "roof deck construction" against) gives **9,032 rows**, of
which 9,005 have non-trivial comments. This is the indexed RAG corpus (`RAG_PERMIT_TYPES` in
`retrieval.py`); the full 115,811-row table remains queryable via ordinary count/rank/trend/lookup.

**Contextualization**: per an explicit build decision (real LLM-per-row contextualization was
costed out — even at Groq's free tier, thousands of calls to contextualize the full corpus was
judged not worth the build time for this project), each row's `context_text` is a **template**
that deterministically prepends its own structured fields before its `comments` text, e.g.:
`"Long Form/Alteration Permit (EXTREN) permit issued 2023-05-01 in Dorchester, declared valuation
$45,000. <comments text>"`. This adapts Anthropic's Contextual Retrieval technique (an LLM
summarizes a chunk's place in a larger surrounding document) to a dataset shape where each row
already *is* its own document — there's no larger document to summarize, so the row's own metadata
serves as the context instead. See `retrieval.py`'s module docstring.

**Retrieval pipeline** (`retrieval.py`): contextual BM25 via DuckDB's `fts` extension
(`PRAGMA create_fts_index`) + contextual dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`,
384-dim, local/CPU, zero API cost, ~500 sentences/sec measured — the full 9k-row corpus indexes in
~18s) + Reciprocal Rank Fusion (k=60, top 30 candidates from each of BM25/dense) + a cross-encoder
reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, also local) over the fused top 20, returning the
final top-N. The embedding index and FTS index are persisted in a dedicated DuckDB file
(`data/processed/permits_rag_index.duckdb`, built once via `python -m boston_query.retrieval`) —
separate from the ordinary `building_permits.parquet` used by the SQL-templated operations, since
`array_cosine_similarity`/FTS need a real table with the embedding column and FTS index, not an
ephemeral view over Parquet.

## Normalization applied in `data_prep.py`

- Filter to `issued_date` between 2022-01-01 and 2024-12-31.
- Cast `issued_date` from TIMESTAMPTZ to plain TIMESTAMP; clean `declared_valuation` to DOUBLE.
- Drop `description`, `applicant`, `total_fees`, `property_id`, `parcel_id`, `gpsx`, `gpsy`,
  `state`, `expiration_date` (see above).
- Write to `data/processed/building_permits.parquet`.

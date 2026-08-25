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

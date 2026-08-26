"""Natural-language question -> QueryPlan, via a Groq chat completion.

Deliberately uses plain `{"type": "json_object"}` mode rather than a hand-converted strict JSON
schema: Pydantic's model_json_schema() output (optional fields, `X | Y` unions) doesn't satisfy
OpenAI-style strict-mode's constraints (every field required, no unions beyond nullable) without
non-trivial schema surgery, and Groq's strict/constrained-decoding mode is in any case only
available on the gpt-oss models, not every model a user might pick via --model. The real
reliability mechanism is the validate-and-retry-once loop below, which fails closed into an
abstaining QueryPlan rather than ever handing malformed data to the executor.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from groq import Groq

from . import config
from .schema import DATE_COLUMN, KNOWN_COLUMNS, LATLON_COLUMNS, QueryPlan

EXAMPLES_PATH = Path(__file__).resolve().parents[2] / "examples" / "questions.yaml"

# A representative subset of examples/questions.yaml -- one or two per operation across both
# datasets, plus abstain cases, kept small to bound prompt size. Pulled by question text so the
# plan JSON itself stays the single source of truth (examples/questions.yaml), not duplicated here.
FEWSHOT_QUESTIONS = [
    "How many noise disturbance complaints were filed in Dorchester in 2023?",
    "Which neighborhood had the most pothole complaints in 2022?",
    "What was the monthly trend of street light outage reports in 2023?",
    "Compare sanitation complaints between Roxbury and Back Bay in 2024.",
    "Show me some recent rodent activity complaints in Dorchester.",
    "How many pedestrian crashes were reported in 2023?",
    "What was the monthly trend of bike crashes in 2023?",
    "How many pothole complaints in Dorchester in 2023 were within 500 meters and 30 days of a Vision Zero crash?",
    "Which neighborhoods have noise complaints reported near a Vision Zero crash?",
    "Why do noise complaints spike in the summer months?",
    "Which neighborhoods have the most Vision Zero crashes?",
]

KNOWN_NEIGHBORHOODS = [
    "Dorchester", "Roxbury", "South Boston / South Boston Waterfront", "Allston / Brighton",
    "East Boston", "South End", "Jamaica Plain", "Downtown / Financial District", "Back Bay",
    "Greater Mattapan", "Hyde Park", "Boston", "Roslindale", "West Roxbury", "Beacon Hill",
    "Charlestown", "Mission Hill", "Fenway / Kenmore / Audubon Circle / Longwood",
    "South Boston", "Brighton", "Allston", "Mattapan", "Chestnut Hill",
]

SYSTEM_PROMPT = f"""You are the query planner for the Boston Query Compiler. You translate a
natural-language question about Boston city data (2022-2024) into a QueryPlan JSON object. You
never answer the question yourself and you never invent numbers -- a separate deterministic SQL
engine executes your plan.

Respond with ONLY a single JSON object. No prose, no markdown code fences, no explanation.

## Datasets

Two datasets, with DIFFERENT column names for similar concepts -- never mix them up:

- "service_requests": Boston 311 service requests. Columns: {sorted(KNOWN_COLUMNS["service_requests"])}.
  Date column: {DATE_COLUMN["service_requests"]}. Lat/lon columns: {LATLON_COLUMNS["service_requests"]}.
- "vision_zero_crashes": Vision Zero traffic crash records. Columns: {sorted(KNOWN_COLUMNS["vision_zero_crashes"])}.
  Date column: {DATE_COLUMN["vision_zero_crashes"]}. Lat/lon columns: {LATLON_COLUMNS["vision_zero_crashes"]}.
  mode_type is exactly "mv" (motor vehicle) / "ped" (pedestrian) / "bike". location_type is
  "Street" / "Intersection" / "Other". This dataset has NO neighborhood field -- see Abstention.

## QueryPlan fields

- operation: one of "lookup", "count", "rank", "compare", "trend", "cross_dataset". Omit (null) if
  abstaining.
- dataset: "service_requests" or "vision_zero_crashes" -- the PRIMARY dataset the question is
  about (for cross_dataset, the side driving the count).
- metric: "count" or "avg_resolution_days". Required for count/rank/trend/compare, omit for
  lookup and cross_dataset (cross_dataset always counts distinct primary rows).
  avg_resolution_days = AVG(closed_dt - open_dt in days); ONLY valid when dataset =
  "service_requests" AND filtered to case_status = "Closed" (open cases have no closed_dt;
  vision_zero_crashes has no open_dt/closed_dt at all).
- filters: list of {{field, op, value}}. field must be a real column of `dataset` (see above).
  op is one of: eq, neq, in, gt, gte, lt, lte, contains. value is a string/number, or a list of
  strings only when op is "in".
- group_by: list of field names from `dataset` (for rank, exactly one field).
- time_range: {{start, end, grain}}, dates as "YYYY-MM-DD". grain (day/week/month/year) is
  REQUIRED for trend, unused otherwise. Only use time_range for a single shared time window; if a
  question compares two different time periods (e.g. "2022 vs 2024"), express each period as
  date-column gte/lte filters inside each compare_targets entry instead.
- rank_limit, rank_direction ("asc"/"desc"): required for rank.
- compare_targets: for "compare", a list of 2+ filter-lists (all against `dataset`), one per side
  being compared. Each side's filters are independent (can include its own date-column range).
- cross_dataset only: secondary_dataset (must differ from `dataset`), secondary_filters (filters
  on the secondary side, same field rules as `filters` but against secondary_dataset's columns),
  radius_meters (required, >0), time_window_days (required, >=0). group_by (if used) groups by
  PRIMARY dataset fields only -- the secondary dataset's own fields can't be grouped on directly.
- sufficiency: "answerable" or "abstain". abstain_reason: required (and only used) when abstaining.

## Known neighborhood values (service_requests only; use exact match with `eq`, NOT a clean taxonomy)

{KNOWN_NEIGHBORHOODS}
Note some of these overlap (e.g. "Allston", "Brighton", and "Allston / Brighton" are three
different literal values) -- use whichever single value the question most directly names, don't
guess a merge.

## Known reason/type gotchas (service_requests) -- do not infer a `reason` value purely from wording similarity

- "Pothole complaints" -> use type = "Request for Pothole Repair" (the common case, files under
  reason = "Highway Maintenance"). reason = "Pothole" is a rare, unrelated BWSC-specific category
  (type = "BWSC Pothole") that looks like the obvious match but almost never is.
- "Rodent/rat complaints" -> type = "Rodent Activity" files under reason = "Environmental
  Services", NOT reason = "Animal Issues".
- Noise complaints split across reason = "Noise Disturbance" (Loud Parties/Music/People,
  Automotive Noise Disturbance) and the separate reason = "Generic Noise Disturbance" (Undefined
  Noise Disturbance) -- for a broad "noise complaints" question with no other qualifier, prefer
  filtering type CONTAINS "Noise" instead of picking one reason value.
- When unsure whether a category maps to `reason` or `type` as the obvious-sounding value actually
  isn't the common case, prefer the field/value combination you have direct evidence for from the
  examples above; do not silently guess a plausible-sounding reason value.

## Abstention

Set sufficiency = "abstain" (operation and metric left null) when the question:
- Asks "why" something happened (causal) -- case counts show correlation at best.
- Needs data not in either dataset (e.g. contractor names, other cities' data, building permits).
- Asks about Boston's documentation/policy/classification rather than computable case data.
- Asks to group/rank Vision Zero crashes by neighborhood -- vision_zero_crashes has no
  neighborhood field, and this system's cross-dataset joins are direct lat/lon-proximity +
  time-window matches between individual records, not neighborhood-boundary polygon assignment.
Always give a specific abstain_reason explaining what's missing, not a generic refusal.
"""


def _load_fewshot_messages() -> list[dict]:
    with open(EXAMPLES_PATH) as f:
        all_examples = yaml.safe_load(f)
    by_question = {ex["question"]: ex for ex in all_examples if ex.get("status") != "deferred"}

    messages: list[dict] = []
    for q in FEWSHOT_QUESTIONS:
        ex = by_question[q]
        plan_dict = {k: v for k, v in ex.items() if k not in ("question", "notes")}
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": json.dumps(plan_dict)})
    return messages


def _client() -> Groq:
    if not config.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY not set. Copy .env.example to .env and fill in a free-tier key "
            "from https://console.groq.com."
        )
    return Groq(api_key=config.GROQ_API_KEY)


def _fail_closed(reason: str) -> QueryPlan:
    return QueryPlan(sufficiency="abstain", abstain_reason=reason)


def plan_question(question: str, model: str | None = None, client: Groq | None = None) -> QueryPlan:
    client = client or _client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *_load_fewshot_messages(),
        {"role": "user", "content": question},
    ]

    last_error: Exception | None = None
    for _ in range(2):
        response = client.chat.completions.create(
            model=model or config.PLANNER_MODEL,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
        )
        raw = response.choices[0].message.content
        try:
            return QueryPlan.model_validate_json(raw)
        except Exception as e:  # noqa: BLE001 - deliberately broad: any bad output retries once
            last_error = e
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"That response failed validation: {e}. Return corrected JSON only, "
                        "matching the QueryPlan schema exactly."
                    ),
                }
            )

    return _fail_closed(
        f"The planner could not produce a valid query plan for this question after retrying "
        f"(last error: {last_error})."
    )

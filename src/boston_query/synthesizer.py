"""Evidence -> prose, via a Groq chat completion. Never asked to compute anything -- only to
phrase numbers/rows it's handed, which are the literal DuckDB/retrieval query results.
"""

from __future__ import annotations

import json
import re

from groq import Groq

from . import config
from .executor import Evidence
from .groq_utils import call_with_retry
from .schema import QueryPlan

SYSTEM_PROMPT = """You answer questions about Boston city data (311 service requests, Vision Zero
crashes, building permits) using ONLY the evidence block you're given -- the literal output of a
query that already ran (SQL for aggregates/lookups, contextual retrieval for search results). You
must:
- Only state numbers that appear verbatim in the evidence. Never round, recompute, estimate, or
  average anything yourself.
- For aggregate/count/rank/trend/compare evidence: be concise, 1-3 sentences, direct answer first.
- For search/lookup evidence (multiple descriptive rows, e.g. building permits found by a
  retrieval query): briefly summarize what was found in prose, naming a few representative permit
  numbers with a short description of what makes each relevant -- don't just list bare IDs with no
  context, and don't try to describe every single row if there are many.
- If the evidence is an empty result set, say plainly that nothing matched -- don't imply a
  zero-shaped answer wasn't checked.
- Do not add caveats, disclaimers, or suggestions beyond what the evidence supports.
"""


def _client() -> Groq:
    if not config.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY not set. Copy .env.example to .env and fill in a free-tier key "
            "from https://console.groq.com."
        )
    return Groq(api_key=config.GROQ_API_KEY)


# Some models (e.g. Qwen, used as an alternate synthesizer model when Groq's default gpt-oss
# quota is exhausted) emit inline <think>...</think> reasoning in the content, unlike gpt-oss
# which separates reasoning into its own response field. Left in, scratch-work numbers inside a
# <think> block could trip the fidelity guard below on numbers that never appear in the actual
# answer.
_THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


def _numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"-?\d[\d,]*(?:\.\d+)?", text))


def _evidence_numeric_tokens(evidence: Evidence) -> set[str]:
    """Every number-looking token that appears anywhere in the evidence, stringified. Covers not
    just numeric (int/float) columns but numbers embedded in dates, addresses, permit numbers,
    etc. -- e.g. a lookup/search result's issued_date=2024-02-06 should let the synthesizer say
    "issued in 2024" without tripping the fidelity guard, since "2024" is genuinely in the
    evidence, just not as its own typed numeric value."""
    tokens: set[str] = set()
    for row in evidence.rows:
        for value in row:
            tokens |= _numeric_tokens(str(value))
            if isinstance(value, int):
                tokens.add(f"{value:,}")
    return tokens


def numeric_fidelity_ok(answer: str, evidence: Evidence, context: str = "") -> bool:
    """Cheap post-hoc guard: every number-looking token in the answer should trace back either to
    a number that actually appears in the evidence rows, or to a number already present in
    `context` (the question/QueryPlan -- e.g. a year or filter value being echoed back, which is
    restatement, not a computed claim). Approximates CLAUDE.md's citation-verifier step without
    the full evidence-ledger machinery."""
    answer_nums = {t.replace(",", "") for t in _numeric_tokens(answer)}
    allowed = {t.replace(",", "") for t in _evidence_numeric_tokens(evidence)}
    allowed |= {t.replace(",", "") for t in _numeric_tokens(context)}
    return answer_nums <= allowed


def synthesize(
    question: str, plan: QueryPlan, evidence: Evidence, model: str | None = None, client: Groq | None = None
) -> str:
    client = client or _client()
    plan_json = plan.model_dump_json(exclude_none=True)
    evidence_block = json.dumps(
        {"columns": evidence.columns, "rows": evidence.rows[:50]}, default=str
    )
    context = f"{question}\n{plan_json}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"QueryPlan: {plan_json}\n\n"
                f"Evidence (ground truth, do not recompute): {evidence_block}"
            ),
        },
    ]

    for _ in range(2):
        response = call_with_retry(
            client.chat.completions.create,
            model=model or config.SYNTHESIZER_MODEL,
            messages=messages,
            temperature=0,
        )
        answer = _THINK_TAG_PATTERN.sub("", response.choices[0].message.content).strip()
        if numeric_fidelity_ok(answer, evidence, context=context):
            return answer
        messages.append({"role": "assistant", "content": answer})
        messages.append(
            {
                "role": "user",
                "content": (
                    "That answer contained a number not present in the evidence block. Rewrite "
                    "the answer using only numbers that appear verbatim in the evidence."
                ),
            }
        )

    # Fail closed: a templated, non-LLM answer is safer than risking a second hallucinated number.
    return f"Evidence: {evidence_block}"

"""3-way evaluation benchmark: naive dense RAG vs. contextual hybrid RAG vs. the full Query
Compiler, over examples/questions.yaml. This is the empirical case for CLAUDE.md's thesis --
retrieval alone (even good, contextual retrieval) can't reliably answer computational questions
that need to be compiled to a deterministic query, not answered from a handful of retrieved rows.

Metrics per system:
- answer_accuracy: fraction of non-abstain-ground-truth questions the system answered correctly
  (LLM-judged against the real computed ground truth).
- numeric_accuracy: same, restricted to questions with a hard numeric ground truth (excludes the
  2 search/qualitative questions, which have no single correct number to check against).
- abstention_rate: fraction of ALL questions where the system declined to give a confident answer
  (correct behavior on the 6 abstain-ground-truth questions, incorrect/overly-cautious elsewhere).
- citation_hallucination_rate (baselines only): fraction of questions where the answer cites a
  record ID that was never actually retrieved -- the Query Compiler is excluded here since its
  numeric-fidelity guard already structurally prevents this class of error, not something this
  benchmark needs to separately test.

Run with `python -m boston_query.benchmark` (needs GROQ_API_KEY and both RAG indices built:
`python -m boston_query.retrieval` and `python -m boston_query.baseline_rag`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml
from groq import Groq

from . import baseline_rag, config
from .executor import connect, execute_plan
from .groq_utils import call_with_retry
from .planner import plan_question
from .schema import QueryPlan
from .synthesizer import synthesize

EXAMPLES_PATH = Path(__file__).resolve().parents[2] / "examples" / "questions.yaml"
RESULTS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "benchmark_results.json"
# Judge shares the planner's model/quota (gpt-oss-120b), not the synthesizer's (gpt-oss-20b) --
# 20b is already the heaviest-loaded model in this benchmark (query_compiler's synthesizer AND
# both baseline answer-generators all use it), and the judge alone fires 3x per question, so
# putting it on 20b too routinely exhausted Groq's free-tier 200k-tokens/day cap for that model
# mid-run. Spreading load across both models' separate daily quotas avoids that.
JUDGE_MODEL = config.PLANNER_MODEL
# Today-only workaround, not a change to the project's real default: config.SYNTHESIZER_MODEL
# (gpt-oss-20b) is what the live CLI actually uses and stays as-is there. But this benchmark's
# cumulative Groq usage today (index-build sanity checks, prior interrupted runs, baseline
# answers) had already driven gpt-oss-20b's free-tier 200k-tokens/day quota to exhaustion before
# the compiler's synthesizer got its turn, stalling the run on retry-backoff for an hour with
# only 2 questions completed. Overriding to a model on its own untouched quota lets the
# benchmark actually finish today; the architecture being measured (planner -> SQL -> evidence ->
# prose) doesn't depend on which model phrases the final prose.
COMPILER_BENCHMARK_SYNTHESIZER_MODEL = "qwen/qwen3.8-27b"

CITED_ID_PATTERN = re.compile(r"\b(?:[A-Z]{1,4}\d{6,8}|1\d{11})\b")

JUDGE_SYSTEM_PROMPT = """You are grading whether a system's answer to a question is correct,
given the real ground truth. Respond with ONLY a JSON object: {"correct": true/false, "abstained":
true/false}.
- "abstained" = true if the system declined to give a specific, confident answer (said it
  couldn't determine the answer, needed more data, or gave only a vague/hedged non-answer).
- If ground_truth_type is "abstain": correct = true if the system ALSO abstained/declined
  (matching the fact that this question genuinely isn't answerable from the data). correct = false
  if the system confidently stated a specific answer anyway (that's a hallucination).
- If ground_truth_type is "numeric": correct = true only if the system's answer states the same
  fact/number as the ground truth (allow reasonable rounding/phrasing, not a different number).
- If ground_truth_type is "qualitative": correct = true if the system's answer is plausibly
  relevant and responsive to the question's intent, false if it's off-topic, empty, or wrong."""


def _load_examples() -> list[dict]:
    with open(EXAMPLES_PATH) as f:
        return [ex for ex in yaml.safe_load(f) if ex.get("status") != "deferred"]


def _ground_truth(con, example: dict) -> dict:
    if example.get("sufficiency") == "abstain":
        return {"type": "abstain", "detail": example["abstain_reason"]}
    if example.get("operation") == "search":
        return {"type": "qualitative", "detail": f"search intent: {example['search_query']}"}
    plan = QueryPlan(**{k: v for k, v in example.items() if k not in ("question", "notes", "status", "reason")})
    evidence = execute_plan(con, plan)
    return {"type": "numeric", "detail": json.dumps(evidence.as_dicts(), default=str)}


def _query_compiler_answer(question: str, con) -> tuple[str, bool]:
    plan = plan_question(question)
    if plan.sufficiency == "abstain":
        return plan.abstain_reason, True
    evidence = execute_plan(con, plan)
    answer = synthesize(question, plan, evidence, model=COMPILER_BENCHMARK_SYNTHESIZER_MODEL)
    return answer, False


def _cited_ids_hallucinated(answer: str, retrieved: list[dict]) -> bool:
    retrieved_ids = {r["source_id"] for r in retrieved}
    cited = set(CITED_ID_PATTERN.findall(answer))
    hallucinated = cited - retrieved_ids
    return len(hallucinated) > 0


def _judge(question: str, ground_truth: dict, answer: str, client: Groq) -> dict:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"ground_truth_type: {ground_truth['type']}\n"
                f"Ground truth: {ground_truth['detail']}\n\n"
                f"System's answer: {answer}"
            ),
        },
    ]
    response = call_with_retry(
        client.chat.completions.create,
        model=JUDGE_MODEL,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0,
    )
    try:
        return json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, KeyError):
        return {"correct": False, "abstained": False}


SYSTEMS = ["query_compiler", "naive_rag", "contextual_rag"]


def _load_results() -> list[dict]:
    if not RESULTS_PATH.exists():
        return []
    with open(RESULTS_PATH) as f:
        return json.load(f)


def _save_results(records: list[dict]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(records, f, indent=2)


def _summarize(records: list[dict]) -> dict:
    summary = {}
    for system in SYSTEMS:
        rows = [r for r in records if r["system"] == system]
        numeric_rows = [r for r in rows if r["ground_truth_type"] == "numeric"]
        total = len(rows)
        summary[system] = {
            "answer_accuracy": sum(r["correct"] for r in rows) / total if total else 0,
            "numeric_accuracy": (
                sum(r["correct"] for r in numeric_rows) / len(numeric_rows) if numeric_rows else 0
            ),
            "abstention_rate": sum(r["abstained"] for r in rows) / total if total else 0,
            "citation_hallucination_rate": (
                sum(r["hallucinated"] for r in rows) / total if total and system != "query_compiler" else None
            ),
            "n": total,
        }
    return summary


def run_benchmark(limit: int | None = None, reset: bool = False, indices: list[int] | None = None) -> dict:
    """Runs all (question, system) pairs from examples/questions.yaml that aren't already in
    RESULTS_PATH, appending each result immediately after it's judged. Safe to re-run after a
    Groq quota interruption -- already-graded pairs are skipped, so no quota is wasted redoing
    work, and a partial run's results are never lost. Pass reset=True to start over from
    scratch (deletes any existing results file first). Pass indices to run only specific
    examples (by position in the non-deferred list) -- e.g. a category-representative subset
    when the free-tier daily quota can't sustain a full 37-question run in one sitting."""
    if reset:
        RESULTS_PATH.unlink(missing_ok=True)

    client = Groq(api_key=config.GROQ_API_KEY)
    examples = _load_examples()
    if indices is not None:
        examples = [examples[i] for i in indices]
    elif limit:
        examples = examples[:limit]

    con = connect()
    embed_model = None
    cross_encoder = None

    records = _load_results()
    done = {(r["question"], r["system"]) for r in records}

    for example in examples:
        question = example["question"]
        remaining = [s for s in SYSTEMS if (question, s) not in done]
        if not remaining:
            continue
        ground_truth = _ground_truth(con, example)
        print(f"\n=== {question}", flush=True)

        for system in remaining:
            if system == "query_compiler":
                answer, abstained = _query_compiler_answer(question, con)
                hallucinated = False
            elif system == "naive_rag":
                retrieved = baseline_rag.naive_search(question, embed_model=embed_model)
                answer = baseline_rag.answer_via_retrieval(question, retrieved, client=client)
                abstained = None  # judged, not detected structurally
                hallucinated = _cited_ids_hallucinated(answer, retrieved)
            else:
                retrieved = baseline_rag.contextual_search(question, embed_model=embed_model, cross_encoder=cross_encoder)
                answer = baseline_rag.answer_via_retrieval(question, retrieved, client=client)
                abstained = None
                hallucinated = _cited_ids_hallucinated(answer, retrieved)

            judgment = _judge(question, ground_truth, answer, client)
            is_abstained = abstained if abstained is not None else judgment.get("abstained", False)

            records.append({
                "question": question,
                "system": system,
                "ground_truth_type": ground_truth["type"],
                "ground_truth_detail": ground_truth["detail"],
                "answer": answer,
                "correct": bool(judgment.get("correct")),
                "abstained": bool(is_abstained),
                "hallucinated": bool(hallucinated),
            })
            _save_results(records)

            answer_preview = answer.replace("\n", " ")[:200] + ("..." if len(answer) > 200 else "")
            print(
                f"  {system}: correct={judgment.get('correct')} abstained={is_abstained}\n"
                f"    answer: {answer_preview}",
                flush=True,
            )

    con.close()
    return _summarize(records)


if __name__ == "__main__":
    summary = run_benchmark()
    print("\n\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))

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
from .planner import plan_question
from .schema import QueryPlan
from .synthesizer import synthesize

EXAMPLES_PATH = Path(__file__).resolve().parents[2] / "examples" / "questions.yaml"
JUDGE_MODEL = "openai/gpt-oss-20b"  # smaller/cheaper than the planner's 120b, conserves quota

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
    answer = synthesize(question, plan, evidence)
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
    response = client.chat.completions.create(
        model=JUDGE_MODEL, messages=messages, response_format={"type": "json_object"}, temperature=0
    )
    try:
        return json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, KeyError):
        return {"correct": False, "abstained": False}


def run_benchmark(limit: int | None = None) -> dict:
    client = Groq(api_key=config.GROQ_API_KEY)
    examples = _load_examples()
    if limit:
        examples = examples[:limit]

    con = connect()
    embed_model = None
    cross_encoder = None

    systems = ["query_compiler", "naive_rag", "contextual_rag"]
    results = {s: {"correct": 0, "abstained": 0, "total": 0, "numeric_total": 0, "numeric_correct": 0, "hallucinated_citations": 0} for s in systems}

    for example in examples:
        question = example["question"]
        ground_truth = _ground_truth(con, example)
        print(f"\n=== {question}")

        for system in systems:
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

            results[system]["total"] += 1
            if judgment.get("correct"):
                results[system]["correct"] += 1
            if is_abstained:
                results[system]["abstained"] += 1
            if hallucinated:
                results[system]["hallucinated_citations"] += 1
            if ground_truth["type"] == "numeric":
                results[system]["numeric_total"] += 1
                if judgment.get("correct"):
                    results[system]["numeric_correct"] += 1

            print(f"  {system}: correct={judgment.get('correct')} abstained={is_abstained}")

    con.close()

    summary = {}
    for system in systems:
        r = results[system]
        summary[system] = {
            "answer_accuracy": r["correct"] / r["total"] if r["total"] else 0,
            "numeric_accuracy": r["numeric_correct"] / r["numeric_total"] if r["numeric_total"] else 0,
            "abstention_rate": r["abstained"] / r["total"] if r["total"] else 0,
            "citation_hallucination_rate": r["hallucinated_citations"] / r["total"] if r["total"] and system != "query_compiler" else None,
            "n": r["total"],
        }
    return summary


if __name__ == "__main__":
    summary = run_benchmark()
    print("\n\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))

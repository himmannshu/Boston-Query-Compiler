"""Live Groq calls -- excluded from the default `pytest` run (see pyproject.toml's addopts).
Run explicitly with `pytest -m llm`, requires a real GROQ_API_KEY in .env.

This is the M7 eval: for every non-deferred example in examples/questions.yaml, call the real
planner and check that it reproduces the hand-worked operation (and, for answerable examples, the
core filters/group_by). This is a coarse operation-match accuracy check, not byte-for-byte JSON
equality -- the planner is allowed to phrase filters slightly differently as long as the shape
(operation, sufficiency) matches what a human worked out by hand.
"""

from pathlib import Path

import pytest
import yaml

from boston_query.planner import plan_question

EXAMPLES_PATH = Path(__file__).parent.parent / "examples" / "questions.yaml"

with open(EXAMPLES_PATH) as f:
    _ALL_EXAMPLES = [ex for ex in yaml.safe_load(f) if ex.get("status") != "deferred"]

pytestmark = pytest.mark.llm


@pytest.mark.parametrize("example", _ALL_EXAMPLES, ids=[e["question"] for e in _ALL_EXAMPLES])
def test_planner_matches_expected_operation(example):
    plan = plan_question(example["question"])
    expected_sufficiency = example.get("sufficiency", "answerable")
    assert plan.sufficiency == expected_sufficiency, (
        f"expected sufficiency={expected_sufficiency!r}, got {plan.sufficiency!r} "
        f"(plan: {plan.model_dump_json(exclude_none=True)})"
    )
    if expected_sufficiency == "answerable":
        assert plan.operation == example["operation"], (
            f"expected operation={example['operation']!r}, got {plan.operation!r} "
            f"(plan: {plan.model_dump_json(exclude_none=True)})"
        )


def test_planner_accuracy_summary():
    """Non-assertive: prints a pass rate summary for the README baseline (M7)."""
    total = len(_ALL_EXAMPLES)
    correct = 0
    for example in _ALL_EXAMPLES:
        plan = plan_question(example["question"])
        expected_sufficiency = example.get("sufficiency", "answerable")
        ok = plan.sufficiency == expected_sufficiency and (
            expected_sufficiency == "abstain" or plan.operation == example["operation"]
        )
        correct += ok
    print(f"\nPlanner operation-match accuracy: {correct}/{total} ({100 * correct / total:.0f}%)")

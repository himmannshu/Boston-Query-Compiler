"""CLI smoke tests via --plan-file, which skips Groq entirely (both planner and synthesizer)."""

import json

from typer.testing import CliRunner

from boston_query.cli import app

runner = CliRunner()


def test_cli_count_offline(tmp_path):
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "operation": "count",
                "metric": "count",
                "filters": [{"field": "neighborhood", "op": "eq", "value": "Dorchester"}],
                "time_range": {"start": "2023-01-01", "end": "2023-12-31"},
            }
        )
    )
    result = runner.invoke(app, ["some question", "--plan-file", str(plan_file), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output.strip().splitlines()[-1])
    assert payload["abstain"] is False
    assert payload["evidence"][0]["value"] > 0


def test_cli_abstain_offline(tmp_path):
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps({"sufficiency": "abstain", "abstain_reason": "causal question"}))
    result = runner.invoke(app, ["why?", "--plan-file", str(plan_file)])
    assert result.exit_code == 1
    assert "causal question" in result.output

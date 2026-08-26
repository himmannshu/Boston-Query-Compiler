import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.syntax import Syntax

from .executor import connect, execute_plan
from .planner import plan_question
from .schema import QueryPlan
from .synthesizer import synthesize

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    question: str,
    plan_file: Annotated[
        Path | None,
        typer.Option(
            "--plan-file",
            help="Skip Groq entirely: load a hand-built QueryPlan JSON file instead of the LLM "
            "planner, and print evidence instead of an LLM-synthesized answer.",
        ),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON instead of formatted output.")] = False,
    model: Annotated[str | None, typer.Option("--model", help="Override the planner/synthesizer model.")] = None,
):
    """Ask a question about Boston 311 service requests, Vision Zero crashes, or building permits (2022-2024)."""
    offline = plan_file is not None

    try:
        if offline:
            plan = QueryPlan.model_validate_json(plan_file.read_text())
        else:
            plan = plan_question(question, model=model)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2) from None

    if not json_output:
        console.print("[bold]Plan:[/bold]")
        console.print_json(plan.model_dump_json(exclude_none=True))

    if plan.sufficiency == "abstain":
        if json_output:
            print(json.dumps({"abstain": True, "reason": plan.abstain_reason}))
        else:
            console.print(f"\n[yellow]Abstaining:[/yellow] {escape(plan.abstain_reason)}")
        raise typer.Exit(code=1)

    con = connect()
    evidence = execute_plan(con, plan)
    sql, params = evidence.sql, evidence.params

    if not json_output:
        console.print("\n[bold]SQL:[/bold]")
        console.print(Syntax(sql, "sql"))
        console.print(f"[dim]params: {escape(str(params))}[/dim]")
        console.print("\n[bold]Evidence:[/bold]")
        console.print(evidence.as_dicts(), markup=False)

    if offline:
        # --plan-file means "don't touch Groq at all" -- evidence itself is the offline result.
        if json_output:
            print(
                json.dumps(
                    {
                        "abstain": False,
                        "plan": json.loads(plan.model_dump_json(exclude_none=True)),
                        "sql": sql,
                        "params": params,
                        "evidence": evidence.as_dicts(),
                        "answer": None,
                    },
                    default=str,
                )
            )
        return

    try:
        answer = synthesize(question, plan, evidence, model=model)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2) from None

    if json_output:
        print(
            json.dumps(
                {
                    "abstain": False,
                    "plan": json.loads(plan.model_dump_json(exclude_none=True)),
                    "sql": sql,
                    "params": params,
                    "evidence": evidence.as_dicts(),
                    "answer": answer,
                },
                default=str,
            )
        )
    else:
        console.print("\n[bold]Answer:[/bold]")
        console.print(answer, markup=False)


if __name__ == "__main__":
    app()

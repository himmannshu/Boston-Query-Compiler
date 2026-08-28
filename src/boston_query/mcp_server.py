"""MCP front-door onto the same planner/executor/synthesizer pipeline api.py and cli.py use --
a second, independent front door on the same core (not a wrapper around api.py), exposing one
tool an MCP client (Claude Desktop, Claude Code, etc.) can call.

Run with `python -m boston_query.mcp_server` (needs the `web` extra installed,
data/processed/*.parquet already built, and GROQ_API_KEY visible to the process -- see README).
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from .executor import connect, execute_plan
from .planner import plan_question
from .synthesizer import synthesize

mcp = MCPServer("boston-query")
_con = connect()


@mcp.tool()
def query_boston_data(question: str) -> dict:
    """Answer a question about Boston 311 service requests, Vision Zero crashes, or building
    permits (2022-2024) by compiling it into a typed query plan and executing it against DuckDB.
    Returns the compiled plan, SQL, evidence rows, and a synthesized prose answer -- or an
    abstain reason if the data can't support an answer (e.g. a causal "why" question)."""
    plan = plan_question(question)
    if plan.sufficiency == "abstain":
        return {"abstain": True, "reason": plan.abstain_reason}

    evidence = execute_plan(_con, plan)
    answer = synthesize(question, plan, evidence)

    return {
        "abstain": False,
        "plan": plan.model_dump(exclude_none=True),
        "sql": evidence.sql,
        "params": evidence.params,
        "evidence": evidence.as_dicts(),
        "answer": answer,
    }


if __name__ == "__main__":
    mcp.run()  # stdio transport (default) -- the standard local-MCP-server pattern

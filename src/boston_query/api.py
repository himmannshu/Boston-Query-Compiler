"""FastAPI front-door onto the same planner/executor/synthesizer pipeline the CLI uses --
mirrors cli.py's --json response shape exactly (see execute_plan/synthesize/plan_question).

Run with `uvicorn boston_query.api:app --reload` (needs the `web` extra installed and
data/processed/*.parquet already built).
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import duckdb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .executor import connect, execute_plan
from .planner import plan_question
from .synthesizer import synthesize

_con: duckdb.DuckDBPyConnection | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _con
    _con = connect()  # fails fast at startup if data/processed/*.parquet is missing
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    model: str | None = None


@app.post("/query")
def query(req: QueryRequest):
    try:
        plan = plan_question(req.question, model=req.model)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    if plan.sufficiency == "abstain":
        return {"abstain": True, "reason": plan.abstain_reason}

    evidence = execute_plan(_con, plan)

    try:
        answer = synthesize(req.question, plan, evidence, model=req.model)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    return {
        "abstain": False,
        "plan": plan.model_dump(exclude_none=True),
        "sql": evidence.sql,
        "params": evidence.params,
        "evidence": evidence.as_dicts(),
        "answer": answer,
    }

"""
eval-harness — FastAPI service for scoring LLM prompt/response pairs.

Endpoints
---------
GET  /health       → Health check.
POST /evaluate     → Score a single prompt/response pair.
POST /batch        → Score multiple prompt/response pairs with summary.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from scorer import batch_evaluate, evaluate

app = FastAPI(
    title="eval-harness",
    description="Rubric-based heuristic scoring for LLM prompt/response pairs.",
    version="0.1.0",
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class EvaluateRequest(BaseModel):
    prompt: str
    response: str


class BatchCase(BaseModel):
    prompt: str
    response: str
    expected_topic: str | None = None


class BatchRequest(BaseModel):
    cases: list[BatchCase]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    """Simple health check."""
    return {"status": "ok", "service": "eval-harness"}


@app.post("/evaluate")
async def evaluate_endpoint(req: EvaluateRequest):
    """Score a single prompt/response pair."""
    scores = evaluate(req.prompt, req.response)
    return scores


@app.post("/batch")
async def batch_endpoint(req: BatchRequest):
    """Score multiple prompt/response pairs with summary statistics."""
    cases = [c.model_dump() for c in req.cases]
    result = batch_evaluate(cases)
    return result

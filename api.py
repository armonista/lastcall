"""Optional local API for the static arena, replay, and fresh Qwen predictions."""
from functools import lru_cache
import random
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import collect
import policy

app = FastAPI(title="Last Call", version="1.0.0", docs_url="/api/docs")
slot = BoundedSemaphore(1)


@lru_cache(maxsize=1)
def model():
    return policy.load_run()


class State(BaseModel):
    risk: float = Field(ge=0, le=1, allow_inf_nan=False)
    remaining: int = Field(ge=1, le=10)
    checks: int = Field(ge=0, le=5)


class Replay(BaseModel):
    game: int = Field(ge=1)
    budget: int = Field(default=3, ge=1, le=5)


@app.get("/api/health")
def health():
    run = model()
    return {"language_model":run["llm"], "games":run["test"]["games"], "training":run["training"]}


@app.post("/api/decision")
def decision(state: State):
    spend, q, rule = policy.decide(state.risk, state.remaining, state.checks, model()["net"])
    return {"decision":"check" if spend else "trust", "values":q, "rule":rule}


@app.post("/api/replay")
def replay(body: Replay):
    run = model()
    if body.game > run["test"]["games"]:
        raise HTTPException(422, "Unknown game")
    start = 10*(body.game-1)
    rows = run["cases"][start:start+10]
    steps = policy.game(rows,run["net"],body.budget)
    caught = sum(m["spend"] and r["gold"] != r["pick"] for r,m in zip(rows,steps))
    return {"steps":steps,"caught":caught,"checks":sum(m["spend"] for m in steps)}


@app.post("/api/live")
def fresh():
    """A generated question only. Never accept arbitrary commands, model URLs or prompts."""
    if not slot.acquire(blocking=False):
        raise HTTPException(429, "A local inference is already running")
    try:
        run = model()
        known = {r["question"] for r in run["cases"]}
        while True:
            r = collect.puzzle(random.randrange(1_000_000, 99_000_000))
            if r["question"] not in known:
                break
        r.update(collect.ask(r, run["llm"]))
        r["risk"] = policy.error_risk(r,run["model"])
        return r
    except (OSError, ValueError, IndexError, KeyError) as exc:
        raise HTTPException(503, "Start Ollama locally with qwen2.5:3b and logprobs support.") from exc
    finally:
        slot.release()


app.mount("/", StaticFiles(directory=policy.ROOT/"docs", html=True), name="arena")

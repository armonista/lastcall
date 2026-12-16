"""Fit the risk model, simulate review decisions, and export a portable experiment."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import dqn
import policy
from collect import LETTERS, puzzle


def fit(x, y):
    scale = StandardScaler().fit(x)
    model = LogisticRegression(C=.35, max_iter=500).fit(scale.transform(x), y)
    return dict(mean=scale.mean_.tolist(), sd=scale.scale_.tolist(),
                bias=float(model.intercept_[0]), weights=model.coef_[0].tolist())


def crossfit(rows):
    x = np.array([policy.observations(row) for row in rows])
    errors = np.array([int(r["pick"] != r["gold"]) for r in rows])
    oof = np.full(len(rows), np.nan)
    for train_idx, val_idx in StratifiedKFold(5, shuffle=True, random_state=9).split(x, errors):
        fold_fit = fit(x[train_idx], errors[train_idx])
        oof[val_idx] = [policy.error_risk(rows[i], fold_fit) for i in val_idx]
    assert np.isfinite(oof).all()
    return fit(x, errors), oof, errors


def audit(rows):
    if len(rows) < 200 or len(rows) % 100:
        raise ValueError("Use at least 200 complete rows in multiples of 100.")
    assert len({r["digest"] for r in rows}) == 1
    assert len({r["question"] for r in rows}) == len(rows)
    for r in rows:
        assert all(r[k] == v for k, v in puzzle(r["id"]).items())
        assert len(set(r["choices"])) == 4 and r["gold"] in LETTERS
        assert 0 <= r["confidence"] <= 1 and len(r["probs"]) == 4
        assert all(0 <= p <= 1 for p in r["probs"])


def prepare(rows, model):
    return [dict(r, risk=policy.error_risk(r, model)) for r in rows]


def evaluate(rows, run):
    """Fixed disjoint games. Resample whole games to estimate paired differences."""
    error = np.array([int(r["pick"] != r["gold"]) for r in rows])
    risk = np.array([r["risk"] for r in rows])
    raw = np.array([1-r["confidence"] for r in rows])
    out = {"accuracy":float(1-error.mean()), "n":len(rows),
           "errors":int(error.sum()), "games":len(rows)//10,
           "invalid":sum(r["pick"] not in list(LETTERS) for r in rows),
           "brier":float(np.mean((risk-error)**2)), "raw_brier":float(np.mean((raw-error)**2)),
           "auc":float(roc_auc_score(error, risk)), "raw_auc":float(roc_auc_score(error, raw)),
           "high_confident_errors":int(((raw < .05) & (error == 1)).sum())}
    out["reliability"] = []
    for j in range(5):
        m = np.minimum(4, (risk*5).astype(int)) == j
        if np.any(m):
            out["reliability"].append(dict(bin=j, count=int(m.sum()), estimated=float(risk[m].mean()),
                                           actual=float(error[m].mean())))
    rng = np.random.default_rng(3901)
    picks = rng.integers(0, out["games"], size=(3000, out["games"]))
    out["budgets"] = {}
    for b in range(1, 6):
        scores = {k:[] for k in ["dqn","confidence","dp","random","oracle"]}
        for start in range(0,len(rows),10):
            batch = rows[start:start+10]
            wrong = error[start:start+10]
            moves = [r["spend"] for r in policy.game(batch, run["net"], b)]
            assert sum(moves) == b
            scores["dqn"].append(float(wrong @ moves))
            for method in ("confidence","dp"):
                moves = policy.baseline(batch, b, method, run)
                assert sum(moves) == b
                scores[method].append(float(wrong @ moves))
            scores["random"].append(float(wrong.sum()*b/10))
            scores["oracle"].append(float(min(b, wrong.sum())))
        result = {k:float(np.mean(s)) for k,s in scores.items()}
        result["intervals"] = {}
        for method in ("dp", "confidence", "random"):
            delta = np.array(scores["dqn"])-np.array(scores[method])
            result["intervals"][method] = np.percentile(delta[picks].mean(1), [2.5,97.5]).tolist()
        out["budgets"][str(b)] = result
    return out


def experiment(rows):
    audit(rows)
    # Collection order is independent of outcomes. No held-out rewards in training.
    n = len(rows)
    a, b = 6*n//10, 7*n//10
    model, oof, miss = crossfit(rows[:a])
    config = dqn.Config()
    net, history = dqn.train(oof, miss, config)
    run = dict(net=net, model=model, history=history, config=asdict(config),
               train_confidence=sorted(r["confidence"] for r in rows[:a]),
               opportunity=policy.opportunity_table(oof.tolist()),
               llm=rows[0]["model"], digest=rows[0]["digest"], training=a)
    valid = prepare(rows[a:b], model)
    run["validation"] = evaluate(valid, run)
    held_out = prepare(rows[b:], model)
    run["test"] = evaluate(held_out, run)
    run["cases"] = [{k:v for k,v in r.items() if k not in {"digest","model"}} for r in held_out]
    return run


def write(run, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text("window.EXPERIMENT = "+json.dumps(run, separators=(",",":"), allow_nan=False)+";\n",
                    encoding="utf8")
    for split in ["validation","test"]:
        s = run[split]
        print(split, s["n"], "wrong", s["errors"], "invalid", s["invalid"], "Brier", round(s["brier"],4))
        print(s["budgets"]["3"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", type=Path, default=policy.ROOT/"data"/"answers.jsonl")
    cli.add_argument("--out", type=Path, default=policy.ROOT/"runs"/"run.js")
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    data = [json.loads(x) for x in args.input.read_text(encoding="utf8").splitlines() if x.strip()]
    with threadpool_limits(1):
        write(experiment(data[:args.limit]), args.out)

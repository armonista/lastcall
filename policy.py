"""Serving code for the error model and the budgeted review agent. Standard library."""
import bisect
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOPICS = ("Clock", "Code", "Queue", "Receipt", "Stock", "Weekday")
HORIZON = 10
MAX_CHECKS = 5


def load_run(path=ROOT / "docs" / "run.js"):
    return json.loads(path.read_text(encoding="utf8").split(" = ", 1)[1].rstrip(";\n "))


def observations(row):
    """Whitelist observable features. Never read the key, proof, row ID or future answers."""
    q = row["question"].lower()
    probs = [*row["probs"], max(0, 1-sum(row["probs"]))]
    entropy = -sum(p * math.log(p) for p in probs if p > 0)
    first, second = sorted(probs, reverse=True)[:2]
    signal = -math.log10(max(1e-8, 1-row["confidence"]))
    values = [signal, entropy, first-second, len(q)/100, q.count("move the"),
              float("coupon" in q), float("rounded" in q), float("before" in q),
              float("[-" in q), float(" - " in q)]
    values += [float(row["topic"] == topic) for topic in TOPICS]
    values += [float(row["pick"] == x) for x in "ABCD"]
    return values


def error_risk(row, model):
    bias = model["bias"]
    for x, mean, sd, w in zip(observations(row), model["mean"], model["sd"], model["weights"]):
        bias += (x-mean)/sd * w
    return 1/(1+math.exp(-max(-50, min(50, bias))))


def state(risk, left, budget):
    return [2*risk-1, left/HORIZON, budget/MAX_CHECKS,
            min(1, budget/left), max(0, left-budget)/HORIZON]


def values(net, features):
    x = features
    for i, layer in enumerate(net):
        x = [bias + sum(a*b for a, b in zip(x, col))
             for bias, col in zip(layer["b"], zip(*layer["w"]))]
        if i+1 < len(net):
            x = [max(0, v) for v in x]
    return x


def decide(risk, left, budget, net):
    if not (1 <= left <= HORIZON and 0 <= budget <= MAX_CHECKS and 0 <= risk <= 1):
        raise ValueError("Invalid decision state")
    q = values(net, state(risk, left, budget))
    if not budget:
        return False, q, "empty"
    if budget >= left:
        return True, q, "enough"
    return q[1] > q[0], q, "learned"


def game(rows, net, budget=3):
    if len(rows) != HORIZON:
        raise ValueError("A game requires ten answers")
    decisions = []
    for i, row in enumerate(rows):
        spend, q, rule = decide(row["risk"], HORIZON-i, budget, net)
        decisions.append(dict(spend=spend, q=q, rule=rule, budget=budget))
        budget -= int(spend)
    return decisions


def opportunity_table(risk_samples):
    """Expected future catches for IID draws from the empirical risk distribution."""
    value = [[0.0]*(MAX_CHECKS+1) for _ in range(HORIZON+1)]
    for t in range(1, HORIZON+1):
        for b in range(1, MAX_CHECKS+1):
            hold, use = value[t-1][b], value[t-1][b-1]
            value[t][b] = sum(max(hold, r+use) for r in risk_samples)/len(risk_samples)
    return value


def baseline(rows, budget, method, run):
    """Online policies. No sorting the current game's unseen future cards."""
    actions = []
    for i, row in enumerate(rows):
        left = HORIZON-i
        if not budget or left <= budget:
            spend = budget > 0
        elif method == "confidence":
            # Spend on the bottom b/t quantile of training token probabilities.
            ordered = run["train_confidence"]
            spend = bisect.bisect_left(ordered, row["confidence"]) / len(ordered) < budget/left
        elif method == "dp":
            future = run["opportunity"][left-1]
            spend = row["risk"] + future[budget-1] > future[budget]
        else:
            raise ValueError(method)
        actions.append(spend)
        budget -= int(spend)
    return actions

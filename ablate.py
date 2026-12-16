"""Repeat DQN vs Double DQN on paired training seeds. No best-seed selection."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from threadpoolctl import threadpool_limits

import dqn
import policy
import train

SEEDS = [71, 87, 103, 119, 135]


def compare(data):
    train.audit(data)
    model, risks, errors = train.crossfit(data[:len(data)*6//10])
    held = train.prepare(data[len(data)*7//10:], model)
    scores = []
    for seed in SEEDS:
        for double in (True, False):
            config = dqn.Config(seed=seed,double=double)
            net, history = dqn.train(risks, errors, config)
            method = "Double DQN" if double else "DQN"
            for budget in range(1,6):
                catches = []
                for j in range(0,len(held),10):
                    game = held[j:j+10]
                    decisions = policy.game(game,net,budget)
                    catches.append(sum(int(a["spend"] and r["pick"] != r["gold"])
                                       for a,r in zip(decisions,game)))
                scores.append(dict(method=method, seed=seed, budget=budget, games=len(catches),
                                   caught=sum(catches), average=round(mean(catches),6)))
            print(method,seed,"3 checks",scores[-3]["average"], flush=True)
    for name in ("Double DQN","DQN"):
        s = [r["average"] for r in scores if r["method"] == name and r["budget"] == 3]
        print(name, "mean", mean(s), "sample SD across training seeds", stdev(s))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/seeds.csv"))
    args = parser.parse_args()
    src = policy.ROOT/"data"/"answers.jsonl"
    with threadpool_limits(1):
        scores = compare([json.loads(line) for line in src.read_text(encoding="utf8").splitlines()])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)

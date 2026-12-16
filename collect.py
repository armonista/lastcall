"""Collect real one-token answers from a local Ollama model. No remote API."""
import argparse
import json
import math
import random
import time
import urllib.request
from pathlib import Path

MODEL = "qwen2.5:3b"
BASE = "http://127.0.0.1:11434/api/"
LETTERS = "ABCD"
PREFIX = ("Solve this multiple choice problem. Reply with one letter only, A, B, C or D. "
          "Do not explain your answer. Choose the correct result.\n\n")


def puzzle(i):
    """Every question has one machine-checkable answer. No LLM judges."""
    r = random.Random(71903 + 131*i)
    kind = r.choice(["Stock", "Clock", "Queue", "Code", "Receipt", "Weekday"])
    level = r.randrange(3)
    n, x, y = r.randint(22, 89), r.randint(3, 17), r.randint(2, 9)
    if kind == "Stock":
        v = n + x
        q = f"A shop has {n} mugs and receives {x} more."
        proof = f"{n} + {x} = {v}."
        if level:
            q += f" It sells {y} mugs."
            proof += f" {v} − {y} = {v-y}."
            v -= y
        if level == 2:
            q += " Half of the remaining mugs, rounded down, are packed away."
            proof += f" Leave {v} − {v//2} = {v-v//2} unpacked."
            v -= v//2
        q += " How many mugs are left unpacked?"
        wrong = [v-1, v+1, n, v+y, n+x, n-x]
    elif kind == "Clock":
        h, m = r.randrange(24), r.randrange(60)
        d = r.randint(5, 39) + 70*level
        def clock(z):
            return f"{z//60%24:02d}:{z%60:02d}"
        t = h*60 + m
        q = f"A timer starts at {clock(t)}. What is the time {d} minutes later on a 24-hour clock?"
        v = clock(t+d)
        proof = f"{t} + {d} = {t+d} minutes from midnight. Wrap at 1,440 minutes to get {v}."
        wrong = [clock(t+d+a) for a in (-60, 10, 1, 60, -10, -1)]
    elif kind == "Queue":
        names = r.sample("Asha Remi Nina Kai Jin Mira Theo Leela Noor Ira Sam Zara".split(), 5)
        q = "A queue starts with " + ", ".join(names) + "."
        history = []
        for k in range(1+level):
            src, dst = r.choice([(0, -1), (-1, 0), (1, 0)])
            q += " Move the " + {0:"first", -1:"last", 1:"second"}[src] + " person to the " + ("back." if dst else "front.")
            name = names.pop(src)
            names.insert(len(names) if dst else 0, name)
            history.append(", ".join(names))
        pos = r.randrange(5)
        q += " Who is " + ["first", "second", "third", "fourth", "last"][pos] + " now?"
        v, wrong = names[pos], names[:]
        proof = "After each move: " + " → ".join(history) + "."
    elif kind == "Code":
        z = [n, x, y, n-x, y+2]
        idx = r.randrange(5)
        expr = [str(idx), str(idx-5), f"{idx+2} - 2"][level]
        q = f"In Python, a = {z}. What does a[{expr}] return?"
        v, wrong = z[idx], z + [n+1,n-2,0]
        proof = f"The expression selects index {idx} in a zero-based list of length 5. The value is {v}."
    elif kind == "Receipt":
        d = [0, x, x+y][level]
        q = f"{y} tickets cost {n} credits each."
        if level:
            q += f" One coupon takes {x} credits off the total."
        if level == 2:
            q += " A second coupon takes one more credit off per ticket."
        q += " What is the total charge?"
        v = n*y-d
        proof = f"{y} × {n} = {y*n}. Total discount is {d}. Pay {v} credits."
        wrong = [v-1, v+1, v+10, n*y, v+x, v+y, v-10]
    else:
        days = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
        idx = r.randrange(7)
        d = r.randint(1, 6) + 7*r.randint(1, 14)
        sign = -1 if level == 2 else 1
        q = f"Today is {days[idx]}. What day is {d} days " + ("before" if sign<0 else "after") + " today?"
        v, wrong = days[(idx+sign*d)%7], days[:]
        proof = f"{d} days is {d//7} weeks and {d%7} days. Move {d%7} days " + ("back" if sign<0 else "forward") + f" to {v}."
    opts = r.sample(list(dict.fromkeys(str(a) for a in wrong if str(a) != str(v))), 3) + [str(v)]
    r.shuffle(opts)
    return dict(id=i, topic=kind, question=q, choices=opts, gold=LETTERS[opts.index(str(v))], proof=proof)


def request(endpoint, body=None):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(BASE+endpoint, data, {"Content-Type":"application/json"}), timeout=90) as f:
        return json.load(f)


def ask(row, model=MODEL):
    options = "  ".join(f"{c}) {v}" for c, v in zip(LETTERS, row["choices"]))
    reply = request("generate", dict(model=model, stream=False, logprobs=True, top_logprobs=10,
        prompt=PREFIX+row["question"]+"\n"+options+"\nAnswer:",
        options=dict(temperature=0, seed=17, num_predict=1, num_ctx=1024)))
    token = reply["logprobs"][0]
    mass = {x["token"]: math.exp(x["logprob"]) for x in token["top_logprobs"]}
    return dict(pick=reply["response"].strip(), probs=[round(mass.get(k, 0), 9) for k in LETTERS],
                confidence=round(math.exp(token["logprob"]), 9))


def collect(path, count):
    path.parent.mkdir(exist_ok=True, parents=True)
    done = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    model = next(m for m in request("tags")["models"] if m["name"] == MODEL)
    digest = model["digest"]
    if done and done[0]["digest"] != digest:
        raise RuntimeError("Model changed. Start a new file.")
    seen = {row["question"] for row in done}
    i = done[-1]["id"]+1 if done else 0
    t0, initial = time.monotonic(), len(done)
    with path.open("a", encoding="utf8") as out:
        while len(done) < count:
            row = puzzle(i)
            i += 1
            if row["question"] in seen:
                continue
            seen.add(row["question"])
            for retry in range(3):
                try:
                    row.update(ask(row))
                    break
                except OSError:
                    if retry == 2:
                        raise
                    time.sleep(1+retry)
            row.update(model=MODEL, digest=digest)
            out.write(json.dumps(row, ensure_ascii=False)+"\n")
            out.flush()
            done.append(row)
            if len(done) % 25 == 0 or len(done)==initial+1:
                print(len(done), "rows", round((time.monotonic()-t0)/(len(done)-initial),3), "s/item", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/answers.jsonl"))
    p.add_argument("--count", type=int, default=600)
    args = p.parse_args()
    collect(args.out, args.count)

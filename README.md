# Last Call

Qwen answered ten questions. You and a neural agent can each verify three of them. Who catches more mistakes?

In round 12, the first question asks for the price of six tickets at 74 credits each. Qwen chose 454. The letter for that answer had 99.6% first-token probability. The answer is 444, and the trained agent let the mistake through.

![Round 12 in the local browser app](preview.png)

## Play

Download the repository, extract it, and open [docs/index.html](docs/index.html) in a browser. On Windows, double-click `Start Last Call.cmd`. All 18 rounds run offline. You can also serve the contents of `docs/` on a static host.

1. Choose **Trust answer** or **Use a check** before seeing the key. A check repairs any error but also costs a credit if the answer is right.
2. Choose **Why?** to inspect the agent's estimated error risk, remaining budget and action values.
3. Finish ten decisions to unlock the replay. Pick a decision and force its opposite. The agent recomputes its remaining choices with the new budget. Download the replay as JSON to examine it independently.
4. In **Benchmarks**, change the check budget. In **Inside the agent**, change a risk estimate and work through a real training update.

The app ships the held-out answers to the browser for a fully offline experience. The agent does not read future answers, but the game is open-book if you inspect the files. Scores are for local practice.

## Experiment

The data contains 600 distinct generated multiple-choice questions about clocks, weekdays, receipts, stock, queues and Python indexing. The experiment used a local Qwen2.5 3B model with greedy single-token generation and stored the selected letter, its probability and four option probabilities. Python computes the keys and explanations. The model never receives a key or explanation in its prompt.

- **Error prediction** uses regularized logistic regression on observable features of the question, answer and next-token distribution. Five-fold cross-fitting supplies the RL agent with error estimates from models that did not fit the same row.
- **Decision making** uses a 1,922-parameter neural network written in NumPy. Its two outputs estimate future mistakes caught by trusting or checking the current answer. The simulator samples sequences of recorded answers. A reward of one requires checking an incorrect answer.
- **Training** uses 24 parallel simulated reviewers, epsilon-greedy exploration, a circular replay buffer, Huber loss, manual backpropagation, Adam and a target network synchronized every 100 updates. Double DQN selects an action with the online network and scores it with the target network.
- **Evaluation** uses the first 360 answers for fitting and replay, the next 60 for validation and the last 180 for 18 disjoint test rounds. There are 12,000 simulated training episodes. The underlying training set still contains just 360 distinct replies.

## Results

Qwen picked the wrong letter on 108 of 180 test questions. On 69 of those errors, the chosen token's probability exceeded 95%. That number measures the next-token distribution under this prompt. It can be a poor estimate of whether the answer is correct.

With 3 checks per round, a simple confidence rule caught the most mistakes among the strategies that could play without the answer key.

| Review strategy | Catches per round | Total corrected |
| --- | ---: | ---: |
| Random allocation, expectation | 1.80 | 32.4 |
| Confidence quantile | 2.22 | 40 |
| Dynamic programming | 2.06 | 37 |
| Double DQN, seed 71 | 2.06 | 37 |
| Perfect foresight, upper bound | 2.94 | 53 |

The confidence rule checks when the current token probability falls below a training quantile determined by remaining checks divided by remaining questions. Dynamic programming estimates the opportunity cost of spending a check from the empirical training risk distribution. Only the perfect-foresight bound sees future mistakes.

Double DQN averaged 0.17 fewer catches per round than the confidence rule. A paired bootstrap over the 18 rounds gave a 95% interval of **−0.61 to +0.28** for the difference. This small experiment cannot establish a winner. The error classifier lowered the Brier score from 0.519 to 0.225, while its ranking AUROC was 0.644 versus 0.654 for raw uncertainty. Better probability estimates did not guarantee better review decisions.

### DQN versus Double DQN

A second experiment repeated training with five paired seeds, holding the questions, split, network shape and training settings fixed. With 3 checks, Double DQN averaged **2.033** catches per round (sample SD 0.063 across seeds). Standard DQN averaged **2.056** (SD 0.096). Changing the target rule did not produce a clear advantage. The arena always uses Double DQN seed 71. All runs evaluated the same 18 rounds, so they do not provide five independent test sets.

[Results for both methods across all five seeds and budgets](experiments/seeds.csv)

## Run and reproduce

For the Python experiments, use Python 3.13 and a virtual environment. Install the dependencies and run these commands from the repository root.

```sh
python -m venv .venv
# Activate the environment before the remaining commands.
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
python ablate.py
python bundle.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. On macOS or Linux use `source .venv/bin/activate`. The commands write to `runs/`, leaving the bundled experiment intact. The single-file HTML uses the experiment currently in `docs/run.js`. To deploy a new fit, review the output first and replace that file with your new `runs/run.js`.

The tests include numerical gradient checks, terminal and forced-action Bellman targets, a feature leakage check, budget invariants, fixed answer examples and the API. Training from the saved answers needs no LLM. Small numerical differences can occur on different systems.

### Local API and fresh inference

```sh
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [the arena](http://127.0.0.1:8000/) or [the interactive API docs](http://127.0.0.1:8000/api/docs). Try `POST /api/decision` with this payload.

```json
{"risk": 0.62, "remaining": 6, "checks": 2}
```

Only `POST /api/live` and data collection require a running local Ollama service with `qwen2.5:3b` and token log probabilities. The live endpoint generates a new question, requests a real model answer and evaluates its risk. Live examples stay outside the frozen experiment.

```sh
ollama pull qwen2.5:3b
python collect.py --count 600 --out runs/answers.jsonl
python train.py --input runs/answers.jsonl --out runs/new-model.js
```

The original model digest is stored with the rows in [data/answers.jsonl](data/answers.jsonl). Regeneration depends on the installed model and inference runtime. The published experiment used the recorded replies, including mistakes. No model weights for Qwen are redistributed.

## Limitations and next experiments

The questions are synthetic and reuse templates across splits. The answers come from one small local model forced to respond with one token. There is no chain-of-thought, tool access or retry. A checker has a perfect answer key, and checking always costs one credit. This setup measures review allocation under those conditions. It cannot estimate general chat reliability or human review quality.

A useful next experiment would hold out whole task families, test a second model, or compare the same prompt under shuffled answer choices. Open an issue with the task generator, expected answer and a test case if you find an ambiguous example.

## Source guide

| File | Responsibility |
| --- | --- |
| [collect.py](collect.py) | Question generation, reference answers, local Qwen inference |
| [policy.py](policy.py) | Feature extraction, inference and baseline policies |
| [dqn.py](dqn.py) | Neural network, gradient calculation, replay and Double DQN |
| [train.py](train.py) | Cross-fitting, evaluation, paired resampling and export |
| [ablate.py](ablate.py) | Paired comparison of DQN and Double DQN |
| [api.py](api.py) | Optional FastAPI service |
| [docs/](docs/) | Offline web app with exported model and examples |
| [LEARN.md](LEARN.md) | Step-by-step exercises and mathematics |

An AI-assisted student project by Aryan Mughal. Inspired by the replay interface in [REWIND](https://github.com/armonista/rewindThis) and the decision and abstention experiments in [Decide](https://github.com/armonista/decide).

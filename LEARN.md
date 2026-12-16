# Last Call · Learn by rebuilding the agent

Use a scratch folder or branch. Make a prediction on paper before running each experiment. Keep the published test set frozen. Once you begin using its results to choose features or settings, collect a fresh test set.

## 1. Follow a single answer

Start with `puzzle(0)` in [collect.py](collect.py). There are 76 mugs. The shop receives 15, sells 8 and packs half of 83 rounded down. It packs 41, leaving **42**. The stored model picked 43. Why is this an interesting one-unit error?

Read the first line of [the corpus](data/answers.jsonl). Match the option letter to the question. Read `pick`, `gold`, `confidence`, and `probs`. First-token probability measures the model's distribution over possible next tokens. It depends on prompt format, option order, the model, and tokenization. A letter can be highly probable and wrong. The four stored probabilities need not sum to 1. A letter missing from the top ten is stored as zero.

**Build** a script using just the standard library to count errors by task on the first 360 lines. Add a second column for wrong answers whose token probability exceeds 95%. Keep a list of five cases you could explain by hand.

## 2. Predict failure

In [policy.py](policy.py), `observations` gives the supervised model a fixed feature vector. Walk through a real row and list the observable inputs. The label is one if the picked letter differs from the answer key.

For feature vector x, subtract the training mean and divide by the training standard deviation. Logistic regression learns weights w and an intercept b. Its estimate is

```text
z = w · standardized(x) + b
p(error | x) = 1 / (1 + exp(-z))
loss = -y log(p) - (1-y) log(1-p)
```

The classifier is regularized. The training features include the question topic, wording cues, token uncertainty and the selected letter. They do not contain the answer key. It is possible to overfit the templates anyway.

**Build** a version of `error_risk` by hand. Check that it matches the saved model to within 1e-8. Predict exactly 0.5 for every row as a control. Its Brier score is always 0.25 since the label is binary. For a good calibration test, compare average predicted error to actual frequency within each risk band.

## 3. Stop training on your own answers

Read `crossfit` in [train.py](train.py). The agent needs realistic estimates of risk during training. If a classifier fits a row and then predicts that same row, it may look much better than it would on a new question.

The training split is divided into five folds. Each fold gets predictions from a classifier trained on the other four, including a separate scaler. Fit the final classifier to all training rows for serving. Validation and test never enter the replay buffer.

**Build** both in-sample and out-of-fold predictions. Compare their Brier scores on training data. Explain why the apparent winner need not win on new questions.

## 4. Derive the decision rule

Consider a stream of questions. You do not see future answers. State is current estimated risk, number of answers left including this one, and checks left. The network also receives two ratios derived from the counts. Actions are trust (0) or check (1). Reward is one for catching a mistake and zero otherwise. One check always costs a credit. No checks or no answers ends the reward-producing part of the episode. If checks cover every remaining answer, checking is always weakly optimal.

With independent future risk draws, a dynamic programming approximation is

```text
V(0,b) = V(t,0) = 0
V(t,b) = E_r max( V(t-1,b), r + V(t-1,b-1) )
```

This treats the risk estimate as the actual error probability. Suppose the last question has mean risk 0.4 and you have one check for two questions. If the current risk is 0.3, save the check. If it is 0.7, spend it. The value of keeping the check is the opportunity cost.

**Build** the two-step table for risks [0, 1] with equal probability. Check that V(2,1) = 0.75. Compare with `opportunity_table` and explain why this is a serious baseline.

## 5. Build the neural network

Open [dqn.py](dqn.py). Follow `encode`, `init`, `forward`, `gradients` and `Adam` in that order. A batch of 96 feature vectors changes shape as follows.

```text
(96,5) → (96,48) → (96,32) → (96,2)
parameters = 5×48 + 48 + 48×32 + 32 + 32×2 + 2 = 1,922
```

The hidden layers use ReLU. The outputs are estimates of future mistakes caught. Two is a perfectly plausible estimate if 3 checks are left. A softmax here would incorrectly force the two values to sum to one.

Only the chosen output receives a direct gradient. For residual e = prediction − target, the Huber derivative is e between −1 and 1 and saturates outside that range. `gradients` divides by batch size and backpropagates through both ReLU masks.

**Build** a numerical gradient check before changing the network. For a random direction d, the directional derivative is approximately [L(w + εd) − L(w − εd)] / (2ε). Compare it to the inner product between d and the analytical gradient. See the finite difference test in [test_project.py](test_project.py).

## 6. Explain Double DQN at a whiteboard

Open **Inside the agent**. Pick a recorded update and hide the target value. Compute it yourself.

```text
next_action = argmax_a Q_online(next_state, a)
target = reward + gamma × (1 - done) × Q_frozen(next_state, next_action)
```

If checking the next answer is forced, use that action. For a terminal transition the target is the reward. Otherwise the online weights choose the action while a separate, periodically copied target network evaluates it. Gamma is 1 because this game ends after ten answers and mistakes have equal weight.

Example for practice: online next values [0.8, 0.6], frozen next values [0.4, 0.9], reward 1 and no forced action. The online network chooses trust and the target is 1.4. A maximum over the frozen network alone would give 1.9. This difference illustrates the selection/evaluation split.

**Build** a new test for a terminal action. Remove the terminal mask and see why the test fails. Then restore it. Describe how replay sampling changes the correlation between training examples. Reusing one model answer many times creates more decision contexts, not more independent language observations.

## 7. Deploy one decision

Run the FastAPI app as described in the README. Use the interactive API docs to test `POST /api/decision` with a risk of 0.6, eight remaining answers and two checks. Repeat with zero checks. Inspect the JSON and trace its origin from Pydantic validation through `policy.decide`.

**Build** a new read-only endpoint for a single game's mistakes. Write a test for an invalid game number. Then explain why the browser can work offline even though the API exists.

## 8. Run a defensible extension

Choose one hypothesis before running an experiment. Examples include replacing the error detector with raw uncertainty, comparing DQN and Double DQN on five seeds, or changing the order of answer choices while keeping each question fixed. Preserve equivalent splits and budgets. Record the denominator, the baseline, and the paired score differences. Keep a fresh set of unseen templates for your final report.

**Interview check**. Explain why a small DP table can outperform a neural agent here, why a high first-token probability is different from actual correctness, and why a game with a perfect answer key cannot establish that a real reviewer would fix every error. If you can answer all three and change a component without breaking the tests, you understand the core experiment.

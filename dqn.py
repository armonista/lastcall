"""Double DQN in NumPy. A batch of actors shares one replay buffer."""
from dataclasses import dataclass

import numpy as np

from policy import HORIZON, MAX_CHECKS


@dataclass(frozen=True)
class Config:
    seed: int = 71
    double: bool = True
    actors: int = 24
    episodes_per_actor: int = 500
    batch: int = 96
    capacity: int = 16384
    warmup: int = 384
    sync: int = 100
    lr: float = 0.0014
    gamma: float = 1.0  # finite horizon, no preference for earlier catches


def encode(r, t, b):
    return np.column_stack([2*r-1, t/HORIZON, b/MAX_CHECKS,
                            np.minimum(1, b/t), np.maximum(0, t-b)/HORIZON])


def init(rng):
    params = []
    for incoming, outgoing in [(5, 48), (48, 32), (32, 2)]:
        scale = np.sqrt(2/incoming) if outgoing > 2 else 0.035
        params.extend([rng.normal(0, scale, (incoming, outgoing)), np.zeros(outgoing)])
    return params


def forward(weights, x):
    w1, b1, w2, b2, w3, b3 = weights
    h1 = np.maximum(0, x @ w1 + b1)
    h2 = np.maximum(0, h1 @ w2 + b2)
    return h2 @ w3 + b3, (x, h1, h2)


def gradients(weights, x, a, targets):
    """Mean Huber loss, with the derivative routed only to the sampled action."""
    q, (_, h1, h2) = forward(weights, x)
    idx = (np.arange(len(x)), a)
    err = q[idx] - targets
    loss = np.where(abs(err) < 1, .5*err**2, abs(err)-.5).mean()
    dq = np.zeros_like(q)
    dq[idx] = np.clip(err, -1, 1)/len(x)
    d2 = (dq @ weights[4].T) * (h2 > 0)
    d1 = (d2 @ weights[2].T) * (h1 > 0)
    return loss, [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ dq, dq.sum(0)]


class Adam:
    def __init__(self, params, lr):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.step, self.lr = 0, lr

    def update(self, params, grads):
        self.step += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m[:] = .9*m + .1*g
            v[:] = .999*v + .001*g*g
            p -= self.lr * (m/(1-.9**self.step)) / (np.sqrt(v/(1-.999**self.step)) + 1e-8)


def bellman(online_next, target_next, reward, done, forced, gamma=1.):
    """Online network selects, frozen target evaluates. No value after termination."""
    best_action = np.where(forced, 1, online_next.argmax(axis=1))
    v = target_next[np.arange(len(reward)), best_action]
    return reward + gamma*np.where(done, 0., v)


def export(weights):
    return [dict(w=w.tolist(), b=b.tolist()) for w, b in zip(weights[::2], weights[1::2])]


def train(risks, errors, config=Config()):
    """Only cross-fitted training observations enter the replay buffer."""
    c = config
    rng = np.random.default_rng(c.seed)
    online = init(rng)
    target = [p.copy() for p in online]
    optimizer = Adam(online, c.lr)
    # State (5), action, reward, next state (5), done, must check next.
    memory = np.zeros((c.capacity, 14))
    total = updates = 0
    history, losses, returns, snapshots = [], [], [], []
    for ep in range(c.episodes_per_actor):
        ids = rng.integers(0, len(risks), (HORIZON, c.actors))
        budget = rng.integers(1, MAX_CHECKS+1, c.actors)
        epsilon = max(.055, 1-1.45*ep/c.episodes_per_actor)
        score = np.zeros(c.actors)
        for i in range(HORIZON):
            t = HORIZON-i
            active = budget > 0
            x = encode(risks[ids[i]], np.full(c.actors, t), budget)
            greedy = forward(online, x)[0].argmax(1)
            act = np.where(rng.random(c.actors) < epsilon, rng.integers(0, 2, c.actors), greedy)
            act = np.where(budget >= t, 1, act) * active
            reward = errors[ids[i]] * act
            score += reward
            budget -= act
            done = (budget == 0) | (t == 1)
            nxt = encode(risks[ids[min(i+1, HORIZON-1)]], np.full(c.actors, max(1,t-1)), budget)
            trans = np.column_stack([x, act, reward, nxt, done, budget >= t-1])[active]
            memory[(total+np.arange(len(trans))) % c.capacity] = trans
            total += len(trans)
            if total < c.warmup or not len(trans):
                continue
            batch = memory[rng.integers(0, min(total, c.capacity), c.batch)]
            nx = batch[:, 7:12]
            selection = online if c.double else target
            y = bellman(forward(selection, nx)[0], forward(target, nx)[0], batch[:, 6],
                        batch[:, 12].astype(bool), batch[:, 13].astype(bool), c.gamma)
            loss, grads = gradients(online, batch[:, :5], batch[:, 5].astype(int), y)
            if c.double and updates in {474, 1674, 3274, 4474}:
                # An actual non-terminal replay item for the browser's Bellman inspector.
                idx = np.flatnonzero((batch[:, 12] == 0) & (batch[:, 13] == 0) & (batch[:, 6] == 1))
                if len(idx):
                    j = idx[0]
                    s = batch[j, :5]
                    a = int(batch[j, 5])
                    snapshots.append(dict(update=updates+1, state=s.tolist(), action=a,
                        reward=float(batch[j,6]), next=nx[j].tolist(),
                        prediction=float(forward(online,s)[0][a]),
                        online=forward(online,nx[j])[0].tolist(),
                        target=forward(target,nx[j])[0].tolist(), y=float(y[j])))
            optimizer.update(online, grads)
            losses.append(loss)
            updates += 1
            if updates % c.sync == 0:
                target = [p.copy() for p in online]
        returns.extend(score.tolist())
        if (ep+1) % 20 == 0:
            history.append(dict(episodes=(ep+1)*c.actors, epsilon=float(epsilon),
                                loss=float(np.mean(losses)), catches=float(np.mean(returns))))
            losses.clear()
            returns.clear()
    return export(online), dict(curve=history, steps=total, updates=updates, snapshots=snapshots)

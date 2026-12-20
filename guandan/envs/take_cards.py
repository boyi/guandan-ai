"""AI decision states. Opponent responses are part of the transition."""

import random
import time

import torch
from torch import nn

from guandan.algorithms.ppo import distribution
from guandan.models.base import ValueNet, mlp


def legal(n):
    return range(1, min(n, 2) + 1)


def state(n):
    return dict(
        observation=[float(i == n) for i in range(1, 8)],
        global_state=[n],
        legal_actions=[str(i) for i in legal(n)],
    )


def transition(n, take, reply=None):
    if take not in legal(n):
        raise ValueError("illegal take")
    if n == take:
        return 0, 1, None
    if reply is None:
        reply = random.choice(legal(n - take))
    if reply not in legal(n - take):
        raise ValueError("illegal reply")
    left = n - take - reply
    return left, -1 if not left else 0, reply


def solve(policy=None):
    """Bottom-up expectation against the uniform responder, no simulation."""
    q, values = {}, {}
    for n in range(1, 8):
        q[n] = {}
        for a in legal(n):
            if n == a:
                q[n][a] = 1.0
            else:
                returns = [values.get(n - a - b, -1.0) for b in legal(n - a)]
                q[n][a] = sum(returns) / len(returns)
        values[n] = (
            max(q[n].values())
            if policy is None
            else sum(policy[n][a - 1] * v for a, v in q[n].items())
        )
    return q, values


class TakeActor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = mlp([7, width, 2], nn.Tanh)

    def forward(self, rows):
        obs = torch.tensor(
            [r["observation"] for r in rows], device=next(self.parameters()).device
        )
        return self.net(obs), torch.stack((obs[:, 0] >= 0, obs[:, 0] == 0), dim=1)


def build(cfg):
    return TakeActor(cfg["actor"]["embedding_dim"]), ValueNet(
        7, cfg["critic"]["hidden_dims"]
    )


@torch.no_grad()
def evaluate(models):
    states = [state(i) for i in range(1, 8)]
    probs = distribution(*models[0](states)).probs.tolist()
    policy = {i: p[: min(i, 2)] for i, p in enumerate(probs, 1)}
    q, optimal = solve()
    _, exact = solve(policy)
    return [
        dict(
            n=i,
            legal=list(legal(i)),
            q=q[i],
            best=[a for a in q[i] if q[i][a] == optimal[i]],
            optimal=optimal[i],
            policy=policy[i],
            exact=exact[i],
            critic=v,
        )
        for i, v in enumerate(models[1](states).tolist(), 1)
    ]


@torch.no_grad()
def collect(cfg, models, version, offset, pool):
    states = [state(i) for i in range(1, 8)]
    start = time.perf_counter()
    pi = distribution(*models[0](states))
    probs, logs, values = (
        pi.probs.tolist(),
        pi.logits.tolist(),
        models[1](states).tolist(),
    )
    inference = time.perf_counter() - start
    counts, rows, wins, games = [0] * 7, [], 0, 0
    while len(rows) < cfg["training"]["rollout_samples"]:
        n, step, history = 7, 0, []
        games += 1
        while n:
            step += 1
            counts[n - 1] += 1
            a = random.choices([1, 2], weights=probs[n - 1])[0]
            left, reward, reply = transition(n, a)
            rows.append(
                dict(
                    **states[n - 1],
                    game_id=offset + games,
                    player_id=0,
                    team_id=0,
                    step=step,
                    history_end=len(history),
                    policy_version=version,
                    action_index=a - 1,
                    action_id=str(a),
                    old_log_prob=logs[n - 1][a - 1],
                    old_value=values[n - 1],
                    reward=reward,
                    terminated=not left,
                    truncated=False,
                )
            )
            history.append(dict(player=0, action_id=str(a), left=n - a))
            if reply:
                history.append(dict(player=1, action_id=str(reply), left=left))
            n = left
        if games == 1:
            replay = dict(game_id=offset + games, history=history, game="take")
        wins += reward == 1
    return (
        rows,
        replay,
        dict(
            games=games,
            visits=counts,
            win_rate=wins / games,
            reward=2 * wins / games - 1,
            inference_s=inference,
            illegal=0,
        ),
    )

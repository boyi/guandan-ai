"""On-policy deep Monte Carlo control with complete seat trajectories."""

import math
import random

import torch

from guandan.algorithms.gae import group_seats
from guandan.algorithms.ppo import actor_inputs
from guandan.models.cards import CardActor


def rates(hp, samples):
    """Use completed decisions so round boundaries and recovery share one clock."""
    lr, eps = hp["actor_lr"], hp["epsilon"]
    if not math.isfinite(lr) or lr <= 0 or not 0 <= eps <= 1:
        raise ValueError("DMC needs a positive learning rate and epsilon in [0, 1]")
    if "linear_decay" not in hp:
        return lr, eps
    spec = hp["linear_decay"]
    if not isinstance(spec, dict) or set(spec) != {
        "start_samples",
        "end_samples",
        "final_lr",
        "final_epsilon",
    }:
        raise ValueError("invalid DMC linear_decay settings")
    start, end = spec["start_samples"], spec["end_samples"]
    low_lr, low_eps = spec["final_lr"], spec["final_epsilon"]
    if not (
        type(start) is int
        and type(end) is int
        and 0 <= start < end
        and 0 < low_lr <= lr
        and 0 <= low_eps <= eps
    ):
        raise ValueError("invalid DMC decay interval or end rates")
    if samples <= start:
        return lr, eps
    if samples >= end:
        return low_lr, low_eps
    t = (samples - start) / (end - start)
    return lr + t * (low_lr - lr), eps + t * (low_eps - eps)


def ranked_values(legal, scores, selected, limit=5):
    """Keep the best candidates and any exploratory pick for the viewer."""
    values = scores[: len(legal)].tolist()
    top = sorted(range(len(legal)), key=values.__getitem__, reverse=True)[:limit]
    if selected not in top:
        top.append(selected)
    return {legal[i]: values[i] for i in top}


class MonteCarloQ(CardActor):
    """One shared action scorer. No centralized critic or bootstrapping."""

    def __init__(self, cfg, samples=0):
        super().__init__(cfg["actor"])
        _, self.epsilon = rates(cfg["training"], samples)

    def forward(self, rows, pad=0):
        scores, mask = super().forward(rows, pad)
        return scores.tanh(), mask

    def probabilities(self, q, mask):
        # Explore uniformly over legal declarations, exploit the first maximum.
        best = q.masked_fill(~mask, -torch.inf).argmax(-1, keepdim=True)
        uniform = mask.float() / mask.sum(-1, keepdim=True)
        return (uniform * self.epsilon).scatter_add(
            1, best, q.new_full(best.shape, 1 - self.epsilon)
        )


def targets(rows):
    """Assign the final team score to every action, including early finishers."""
    for track in group_seats(rows):
        if not track[-1]["terminated"] or any(r["truncated"] for r in track):
            raise ValueError("Monte Carlo requires a complete game")
        for row in track:
            row["return"] = track[-1]["reward"]


def update(rows, models, optimizers, cfg):
    (net,), (optimizer,) = models, optimizers
    order = list(range(len(rows)))
    size = cfg["minibatch_samples"]
    total = grad = count = 0
    for _ in range(cfg["epochs"]):
        random.shuffle(order)
        for start in range(0, len(order), size):
            batch = [rows[i] for i in order[start : start + size]]
            # Only the selected action has a sampled return. Its score does
            # not depend on the other candidates or the amount of padding.
            inputs = actor_inputs(batch)
            for x, r in zip(inputs, batch):
                x["legal_actions"] = [r["action_id"]]
            q = net(inputs)[0].flatten()
            target = q.new_tensor([r["return"] for r in batch])
            loss = (q - target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            total += loss.item() * len(batch)
            grad += norm.item() * len(batch)
            count += len(batch)
    return dict(
        q_loss=total / count,
        grad_norm=grad / count,
        epsilon=net.epsilon,
        optimized=count,
        actor_lr=optimizer.param_groups[0]["lr"],
        mean_q=sum(r["old_q"] for r in rows) / len(rows),
        mean_return=sum(r["return"] for r in rows) / len(rows),
    )

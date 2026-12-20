"""Public information and candidate embeddings. No critic data in actor.forward."""

from functools import lru_cache

import numpy as np
import torch
from torch import nn

from guandan.envs.guandan_env import observe, parse
from guandan.models.base import mlp
from guandan.models.history import History

ACTION = 54 + 11 + 13 + 3
OBS = 108 + ACTION + 4 + 13 + 4 + 1
TOKEN = ACTION + 4 + 4
GLOBAL = OBS + 216 + 4 + TOKEN


def one(index, length):
    return [float(index == i) for i in range(length)]


@lru_cache(maxsize=65536)
def encode(key):
    if key is None:
        return (0.0,) * ACTION
    kind, power, cards, wild = parse(key)
    counts, subs = [0] * 54, [0] * 13
    for card in cards:
        counts[card] += 1
    for rank in wild:
        subs[rank - 2] += 1
    return (
        *counts,
        *one(kind, 11),
        *subs,
        len(cards) / 10,
        power / 18,
        float(kind == 0),
    )


def token(event, seat):
    left = event["left"]
    return [
        *encode(event["action_id"]),
        *one((event["player"] - seat) % 4, 4),
        *(left[(seat + i) % 4] / 27 for i in range(4)),
    ]


def actor_row(o, s, legal, history):
    """Build inference features using only the acting seat's observation."""
    obs = [
        *o["hand"],
        *o["played"],
        *encode(o["top"]),
        *(n / 27 for n in o["remaining"]),
        *one(o["level"] - 2, 13),
        *one(o["owner"], 4),
        float(o["lead"]),
    ]
    return dict(
        observation=obs,
        legal_actions=legal,
        history_end=len(history),
        player_id=s,
        team_id=s % 2,
        _history=history,
    )


def decision(view, history):
    s = view["turn"]
    row = actor_row(observe(view, s), s, view["legal"], history)
    last = token(history[-1], s) if history else [0] * TOKEN
    row["global_state"] = row["observation"] + sum(view["hands"], []) + one(s, 4) + last
    return row


class CardActor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["embedding_dim"]
        self.local = mlp([OBS, d, d])
        self.action = mlp([ACTION, d, d])
        self.temporal = cfg["architecture"] == "transformer"
        if self.temporal:
            self.history = History(cfg, TOKEN)
            self.fusion = mlp([2 * d, d, d])
        self.score = mlp([2 * d, 128, 64, 1])

    def context(self, rows, device):
        local = self.local(
            torch.tensor(
                [r["observation"] for r in rows], dtype=torch.float, device=device
            )
        )

        if self.temporal:
            return self.fusion(
                torch.cat((local, self.history.gather(rows, token)), dim=-1)
            )
        return local

    def forward(self, rows, pad=0):
        device = next(self.parameters()).device
        h = self.context(rows, device)
        lengths = [len(r["legal_actions"]) for r in rows]
        if not all(lengths):
            raise ValueError("no legal candidates")
        # Encode real actions only. Padding applies to the scalar scores.
        x = np.asarray(
            [encode(a) for r in rows for a in r["legal_actions"]], dtype=np.float32
        )
        e = self.action(torch.from_numpy(x).to(device))
        indices = torch.from_numpy(np.repeat(np.arange(len(rows)), lengths)).to(device)
        scores = self.score(torch.cat((h[indices], e), -1)).flatten()
        width = max(lengths) + pad
        mask = (
            torch.arange(width, device=device)[None, :]
            < torch.tensor(lengths, device=device)[:, None]
        )
        logits = scores.new_zeros(mask.shape).masked_scatter(mask, scores)
        return logits, mask

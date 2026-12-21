"""Public information and candidate embeddings. No critic data in actor.forward."""

from functools import lru_cache

import numpy as np
import torch
from torch import nn

from guandan.envs.guandan_env import observe, parse
from guandan.models.base import mlp
from guandan.models.history import History

ACTION = 54 + 11 + 13 + 3
LEVEL_OFFSET = 108 + ACTION + 4
OBS = LEVEL_OFFSET + 13 + 4 + 1
TOKEN = ACTION + 4 + 4
GLOBAL = OBS + 216 + 4 + TOKEN
REMAINING = 54 + 7 + 3
SUMMARY_SCALE = np.asarray([15, 15, 2, 6, 10, 6, 10], dtype=np.float32)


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


@lru_cache(maxsize=32768)
def _summaries(hand, level, actions):
    # Cache only discrete, model-independent facts across PPO epochs. Never
    # cache embeddings, history, or information about other players' hands.
    from guandan._engine import remaining

    cards = [c for c, count in enumerate(hand) for _ in range(count)]
    return b"".join(remaining(cards, level, [parse(key)[2] for key in actions]))


def remaining_features(rows, actions, indices):
    """One row per real candidate in the same order as the action encoder."""
    hands = np.asarray([r["observation"][:54] for r in rows], dtype=np.uint8)
    summaries = []
    for row, hand in zip(rows, hands):
        ranks = row["observation"][LEVEL_OFFSET : LEVEL_OFFSET + 13]
        level = ranks.index(1.0) + 2
        summaries.append(_summaries(hand.tobytes(), level, tuple(row["legal_actions"])))
    features = np.empty((len(actions), REMAINING), dtype=np.float32)
    features[:, :54] = hands[indices] - actions[:, :54]
    stats = np.frombuffer(b"".join(summaries), dtype=np.uint8).reshape(-1, 7)
    features[:, 54:61] = stats / SUMMARY_SCALE
    features[:, 61] = features[:, :54].sum(axis=1) / 27
    features[:, 62] = stats[:, 0] == 0  # empty after the move
    features[:, 63] = stats[:, 0] == 1  # one lead would clear the rest
    return features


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
        if cfg.get("remaining_hand"):
            # A zero initial projection preserves both the original logits and
            # the RNG position for the independently initialized critic.
            self.remaining = nn.Parameter(torch.zeros(REMAINING, d))
        else:
            self.remaining = None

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
        owners = np.repeat(np.arange(len(rows)), lengths)
        if self.remaining is not None:
            features = torch.from_numpy(remaining_features(rows, x, owners)).to(device)
            e = e + features @ self.remaining
        indices = torch.from_numpy(owners).to(device)
        scores = self.score(torch.cat((h[indices], e), -1)).flatten()
        width = max(lengths) + pad
        mask = (
            torch.arange(width, device=device)[None, :]
            < torch.tensor(lengths, device=device)[:, None]
        )
        logits = scores.new_zeros(mask.shape).masked_scatter(mask, scores)
        return logits, mask

"""Causal public histories shared only within one (event stream, seat)."""

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class EventStream(list):
    """Append-only public log. Cache numeric tokens, never learned features."""

    def __init__(self):
        super().__init__()
        self.buffers = {}

    def prefix(self, seat, end, tokenize, width):
        if seat not in self.buffers:
            self.buffers[seat] = [np.empty((64, width), np.float32), 0]
        data, start = self.buffers[seat]
        if end > len(data):
            data = np.resize(data, (max(end, len(data) * 2), width))
        if end > start:
            data[start:end] = [tokenize(e, seat) for e in self[start:end]]
            self.buffers[seat] = [data, end]
        return data[:end]


class Block(nn.Module):
    def __init__(self, dim, heads, ff):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attention.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(self.norm2(x))


class History(nn.Module):
    def __init__(self, cfg, width):
        super().__init__()
        d = cfg["embedding_dim"]
        if cfg["dropout"] != 0 or d % cfg["num_heads"] or d % 2:
            raise ValueError("use zero dropout and even dimension divisible by heads")
        self.embed = nn.Linear(width, d)
        self.bos = nn.Parameter(torch.zeros(1, 1, d))
        self.layers = nn.Sequential(
            *(
                Block(d, cfg["num_heads"], cfg["ff_dim"])
                for _ in range(cfg["num_layers"])
            ),
            nn.LayerNorm(d),
        )
        # The proven game bound is 432 turns. Extend sinusoidal positions if
        # the configured profiling window is exceeded, never drop real events.
        freq = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        angles = torch.arange(max(432, cfg["max_sequence_length"]) + 1)[:, None] * freq
        self.register_buffer(
            "positions", torch.cat((angles.sin(), angles.cos()), 1), persistent=False
        )

    def forward(self, x):
        b, n, _ = x.shape
        if n >= len(self.positions):
            raise ValueError("public history exceeds supported game bound")
        x = torch.cat((self.bos.expand(b, -1, -1), self.embed(x)), 1)
        # Right padding occurs after all queried positions. Causality hides it.
        return self.layers(x + self.positions[: n + 1])

    def gather(self, rows, tokenize):
        groups, indices, ends, lengths = {}, [], [], []
        for r in rows:
            history, seat, end = r["_history"], r["player_id"], r["history_end"]
            if not 0 <= end <= len(history):
                raise ValueError("bad history_end")
            key = id(history), seat
            if key not in groups:
                groups[key] = (len(groups), history)
                lengths.append(0)
            idx = groups[key][0]
            lengths[idx] = max(lengths[idx], end)
            indices.append(idx)
            ends.append(end)
        x = np.zeros(
            (len(groups), max(lengths), self.embed.in_features), dtype=np.float32
        )
        for (_, s), (i, events) in groups.items():
            if lengths[i]:
                x[i, : lengths[i]] = (
                    events.prefix(s, lengths[i], tokenize, x.shape[-1])
                    if isinstance(events, EventStream)
                    else [tokenize(e, s) for e in events[: lengths[i]]]
                )
        device = self.bos.device
        all_positions = self(torch.from_numpy(x).to(device))
        return all_positions[
            torch.tensor(indices, device=device), torch.tensor(ends, device=device)
        ]

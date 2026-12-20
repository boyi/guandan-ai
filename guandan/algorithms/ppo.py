import random
import time

import numpy as np
import torch
from torch.distributions import Categorical

from .gae import group_seats


def distribution(logits, mask):
    if not mask.any(dim=-1).all():
        raise ValueError("decision without legal action")
    return Categorical(logits=logits.masked_fill(~mask, -torch.inf))


def surrogate(ratio, advantage, eps):
    bounded = ratio.clamp(1 - eps, 1 + eps)
    raw, clipped = ratio * advantage, bounded * advantage
    return torch.minimum(raw, clipped), bounded, raw, clipped


def batches(rows, config):
    tracks = group_seats(rows)
    random.shuffle(tracks)
    batch, tokens, candidates = [], 0, 0
    for track in tracks:
        for row in track:
            length, count = row["history_end"] + 1, len(row["legal_actions"])
            if batch and (len(batch) >= config["minibatch_samples"]
                          or tokens + length > config.get("max_tokens", 32768)
                          or candidates + count > config.get("max_candidates", 32768)):
                yield batch
                batch, tokens, candidates = [], 0, 0
            batch.append(row)
            tokens += length
            candidates += count
    if batch:
        yield batch


def terms(batch, models, cfg):
    actor, critic = models
    logits, mask = actor(batch)
    pi = distribution(logits, mask)
    def col(name, dtype=torch.float):
        return torch.tensor([r[name] for r in batch], device=logits.device, dtype=dtype)
    logp = pi.log_prob(col("action_index", torch.long))
    diff = logp - col("old_log_prob")
    ratio = diff.exp()
    best, bound, raw, clip = surrogate(ratio, col("advantage"), cfg["clip_epsilon"])
    entropy = pi.entropy()
    v = critic(batch)
    mse = (v - col("value_target")).square()
    stats = dict(actor_loss=-best - cfg["entropy_coef"] * entropy, critic_loss=mse,
                 policy_loss=-best, entropy=entropy, kl=ratio - 1 - diff, ratio=ratio,
                 ratio_sq=ratio.square(), outside=(ratio != bound).float(),
                 flat=(clip < raw).float(), log_prob=logp, value=v, raw=raw,
                 clipped=clip, bounded_ratio=bound)
    return stats, logits, pi.probs


def snapshot(stats, logits, probs, index, row):
    d = {k: v[index].detach().item() for k, v in stats.items()}
    d["branch"] = ("clip" if d["flat"] else "tie" if d["raw"] == d["clipped"] else "raw")
    d["actions"] = {key: dict(logit=l, probability=p)
                    for key, l, p in zip(row["legal_actions"], logits[index].tolist(),
                                         probs[index].tolist())}
    return d


@torch.no_grad()
def capture(rows, models, cfg, traces, name):
    if not rows:
        return
    out = terms(rows, models, cfg)
    for i, row in enumerate(rows):
        traces[id(row)]["snapshots"][name] = snapshot(*out, i, row)


def update(rows, models, optimizers, cfg):
    watch = [r for r in rows if r["game_id"] == rows[0]["game_id"]][:12]
    traces = {id(r): dict(sample={k: v for k, v in r.items() if not k.startswith("_")},
                          snapshots={}) for r in watch}
    capture(watch, models, cfg, traces, "start")
    totals, count, backward = {}, 0, 0.
    stop, number = None, 0
    for epoch in range(cfg["ppo_epochs"]):
        for batch in batches(rows, cfg):
            number += 1
            stats, logits, probs = terms(batch, models, cfg)
            means = {k: t.mean() for k, t in stats.items()}
            if not torch.isfinite(torch.stack(list(means.values()))).all():
                raise FloatingPointError("non-finite PPO terms")
            if number == 1:
                drift = (stats["ratio"] - 1).abs().max().item()
                if drift > 2e-4:
                    raise ValueError(f"sampling mismatch {drift}")
            if means["kl"].item() > cfg["target_kl"]:
                stop = dict(epoch=epoch + 1, batch=number, kl=means["kl"].item())
                break
            picked = []
            for i, row in enumerate(batch):
                if id(row) in traces and epoch == 0:
                    traces[id(row)]["snapshots"]["before"] = snapshot(stats, logits, probs, i, row)
                    picked.append(row)
            begin = time.perf_counter()
            for kind, model, opt in zip(("actor", "critic"), models, optimizers):
                opt.zero_grad(set_to_none=True)
                means[kind + "_loss"].backward()
                means[kind + "_grad_norm"] = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
                opt.step()
            summary = dict(zip(means, torch.stack(list(means.values())).detach().tolist()))
            backward += time.perf_counter() - begin
            for row in picked:
                trace = traces[id(row)]
                trace["batch"] = dict(index=number, size=len(batch), **summary)
                for key in ["actor_loss", "critic_loss"]:
                    trace["batch"]["sample_" + key] = trace["snapshots"]["before"][key] / len(batch)
            capture(picked, models, cfg, traces, "after")
            for k, val in summary.items():
                totals[k] = totals.get(k, 0.) + val * len(batch)
            count += len(batch)
        if stop:
            break
    if not count:
        raise RuntimeError("no valid PPO step")
    capture(watch, models, cfg, traces, "end")
    for trace in traces.values():
        start = trace["snapshots"]["start"]["actions"]
        for view in trace["snapshots"].values():
            for key, a in view["actions"].items():
                a["delta"] = a["probability"] - start[key]["probability"]
                a["logit_delta"] = a["logit"] - start[key]["logit"]
    metrics = {k: value / count for k, value in totals.items()}
    metrics.update(ratio_std=max(0., metrics.pop("ratio_sq") - metrics["ratio"]**2)**.5,
                   first_ratio_error=drift, early_stop=stop, backward_s=backward,
                   actor_lr=optimizers[0].param_groups[0]["lr"],
                   critic_lr=optimizers[1].param_groups[0]["lr"], optimized=count)
    return metrics, list(traces.values())

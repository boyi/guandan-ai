import random
import numpy as np
import torch


def encoding(cfg):
    return "v1-remaining" if cfg.get("actor", {}).get("remaining_hand") else "v1"


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def rng_state(backend):
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        cpu=torch.get_rng_state(),
        accelerator=None
        if backend == "cpu"
        else getattr(torch, backend).get_rng_state(),
    )


def restore(state, backend):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["accelerator"] is not None and backend != "cpu":
        getattr(torch, backend).set_rng_state(state["accelerator"])

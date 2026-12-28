"""Pack variable-size edit graphs into the fixed tensor layout used during training."""

import numpy as np
from .operations import MAX_N, MAX_E, MAX_SETS


def collate_one(g, supervised=True):
    n = len(g["nodes"])
    e = len(g["edges"])
    s = len(g["sets"])

    def pad(v, k):
        out = np.zeros((k,) + v.shape[1:], v.dtype)
        out[: len(v)] = v
        return out

    out = dict(
        x=pad(g["nodes"], MAX_N),
        pair=pad(g["pairs"], MAX_E),
        edge=pad(g["edges"], MAX_E),
        sub=pad(g["sets"], MAX_SETS),
        n=n,
        e=e,
        s=s,
        pre=g["pre"],
        raw=g["global_x"],
    )
    if supervised:
        out.update(
            votes=pad(g["votes"], MAX_N),
            state_counts=g["state_counts"],
            base=g["base"],
            full=g["full"],
            rewards=pad(g["rewards"], MAX_SETS),
            inter=pad(g["interaction"], MAX_E),
            labels=g["labels"],
            support=g["support"],
        )
    return out


def collate(items, supervised=True):
    batch = [collate_one(g, supervised) for g in items]
    return {k: np.stack([a[k] for a in batch]) for k in batch[0]}

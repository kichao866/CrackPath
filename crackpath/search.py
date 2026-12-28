"""Bounded local search using only predicted quantities. No oracle mask or annotation access."""

import torch, numpy as np
from .graph import E_GAIN, N_GAIN, invgain, incidence
from .operations import MAX_E, MAX_N, MAX_SETS
from .batch import collate


def to_inputs(rows, device="cpu"):
    return {k: torch.from_numpy(a).to(device) for k, a in collate(rows, False).items()}


def adjust_node(z, regularizer=0.0, sign=0.0, safety=0.0):
    n = z["node"]
    extra = safety * z["safe_delta"] if safety else 0.0
    return (
        invgain(n[..., 0], N_GAIN)
        + sign * torch.tanh(n[..., 1].float() * 0.5)
        - regularizer
        + extra
    ) * z["valid"]


def adjust_edge(z, scale=1.0):
    return invgain(z["inter"][..., 0], E_GAIN) * scale * z["edge_valid"]


def score_candidates(
    net, z, bits, mix=0.5, l2=0.0, edge_scale=1.0, sign=0.0, style="multi", safety=0.0
):
    m, t = incidence(bits, z["pair"])
    n = adjust_node(z, l2, sign, safety)
    e = adjust_edge(z, edge_scale)
    simple = torch.bmm(m, n[..., None]).squeeze(-1)
    count = m.sum(2)
    if style == "independent" or net.independent:
        return simple
    pair = simple + torch.bmm(t, e[..., None]).squeeze(-1)
    if style == "pair" or mix == 0:
        return pair
    g = net.combine(z, bits)["group"] - l2 * count
    if safety:
        g = g + safety * torch.bmm(m, z["safe_delta"][..., None]).squeeze(-1)
    return torch.where(count >= 3, (1 - mix) * pair + mix * g, pair)


@torch.inference_mode()
def choose(net, batch, params=None, z=None, style="multi", beam=4, depth=3):
    # Start from all singletons, neighbouring pairs, connected groups and ranked prefixes.
    if params is None:
        params = {}
    if z is None:
        z = net.encode(**{k: batch[k] for k in ("x", "edge", "pair", "n", "e")})
    n = adjust_node(z, params.get("l2", 0.0), params.get("sign", 0.0), params.get("safety", 0.0))
    bits = 1 << torch.arange(MAX_N, device=n.device)
    indep = ((n > 0).long() * bits).sum(1)
    if style == "independent" or net.independent:
        return indep, n.clamp_min(0).sum(-1)
    prefixes = bits[n.argsort(1, descending=True)]  # invalid nodes are filtered below
    valid_bits = (1 << batch["n"].long()) - 1
    prefixes = prefixes.cumsum(-1) & valid_bits[:, None]
    start = torch.cat((batch["sub"].long(), indep[:, None], prefixes), dim=1)

    def best(candidates):
        scores = score_candidates(net, z, candidates, style=style, **params)
        # Deterministic ties, prefer no operation at equal utility.
        scores = scores - (candidates > 0) * 1.0e-8
        top, idx = torch.topk(scores, beam, dim=1)
        return candidates.gather(1, idx), top

    chosen, values = best(start)
    # Coordinate flips can add or retract operations. Keep the incumbent and the empty plan.
    for _ in range(depth):
        options = (chosen[:, :, None] ^ bits[None, None, :]).flatten(1) & valid_bits[:, None]
        new, sc = best(torch.cat([chosen, options], dim=1))
        chosen, values = new, sc
    return chosen[:, 0], values[:, 0]


def score_options(net, batch, z, configs):
    return [choose(net, batch, params, z, style) for params, style in configs]


def ranked_value(out, w):
    score = (
        out[:, 8]
        + w[0] * out[:, 0]
        + w[1] * (out[:, 1] - out[:, 2])
        + w[2] * (out[:, 4] - out[:, 3])
        + w[3] * out[:, 7]
    )
    return score / out[:, 5].clamp_min(0.01)

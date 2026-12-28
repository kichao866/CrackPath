"""Graph, transition, and pre-restoration decision models. Forward signatures contain no reference annotations."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv
from .operations import MAX_N, MAX_E, MAX_SETS

REVISION = True  # Protocol 2, used for every released model.
H = 128
N_GAIN = 0.004
E_GAIN = 0.00035
M_GAIN = 0.012


def mlp(a, b, c, drop=0.0):
    return nn.Sequential(
        nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU(), nn.Dropout(drop), nn.Linear(b, c)
    )


def masked_mean(x, m):
    return (x * m).sum() / m.sum().clamp_min(1)


def masked_norm(x, valid):
    rows = x[valid]
    return rows.mean(0), rows.std(0, unbiased=False).clamp_min(1.0e-3)


def mask_counts(count, k):
    return torch.arange(k, device=count.device)[None] < count[:, None]


def rowgather(x, i):
    return x.gather(1, i[..., None].expand(-1, -1, x.shape[-1]))


def incidence(bits, pair):
    m = (bits.long()[..., None] >> torch.arange(MAX_N, device=bits.device)) & 1
    i, j = pair.unbind(-1)
    a = m.gather(2, i[:, None].expand(-1, m.shape[1], -1))
    b = m.gather(2, j[:, None].expand(-1, m.shape[1], -1))
    return m.float(), (a * b).float()


def invgain(v, scale):
    return torch.sinh(v.float().clamp(-5.0, 5.0)) * scale


def transform(v, scale):
    return torch.asinh(v.float() / scale)


class PathGraph(nn.Module):
    def __init__(self, state=True, interaction=True, matched=False, independent=False):
        super().__init__()
        self.use_state = state
        self.use_inter = interaction
        self.matched = matched
        self.independent = independent
        for k, d in [("x", 56), ("edge", 14)]:
            self.register_buffer(k + "mu", torch.zeros(d))
            self.register_buffer(k + "sd", torch.ones(d))
        self.node_in = mlp(56, H, H, 0.08)
        self.edge_in = mlp(14, 64, H)
        self.state_head = mlp(H, 64, 8)
        self.state_proj = nn.Linear(8, H)
        self.convs = nn.ModuleList(
            [GINEConv(mlp(H, H, H, 0.05), train_eps=True, edge_dim=H) for _ in range(2)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(2)])
        if REVISION:
            self.impact = mlp(H, 96, 4, 0.07)
            self.state_refine = mlp(H, 64, 8, 0.07)
        self.node_gain = mlp(H, 64, 2)
        self.pair_fusion = mlp(H * 3, H, 64, 0.05)
        self.inter_gain = mlp(64, 48, 2)
        self.group_gain = mlp(H + 64 + 5, 128, 2, 0.08)

    @torch.no_grad()
    def fit_norm(self, d):
        for name, select in [
            ("x", mask_counts(d["n"], MAX_N)),
            ("edge", mask_counts(d["e"], MAX_E)),
        ]:
            m, s = masked_norm(d[name], select)
            getattr(self, name + "mu").copy_(m)
            getattr(self, name + "sd").copy_(s)

    def encode(self, x, edge, pair, n, e):
        B = x.shape[0]
        N = x.shape[1]
        dev = x.device
        v = mask_counts(n, MAX_N)
        valid = mask_counts(e, MAX_E)
        h = self.node_in(((x - self.xmu) / self.xsd).clamp(-6, 6))
        edge = self.edge_in(((edge - self.edgemu) / self.edgesd).clamp(-6, 6))
        state = self.state_head(h).view(B, N, 2, 4)
        if self.use_state:
            h = h + self.state_proj(state.softmax(-1).flatten(2))
        if not self.independent:
            edges = pair + torch.arange(B, device=dev)[:, None, None] * N
            edges = torch.where(valid[..., None], edges, B * N)
            i, j = edges.flatten(0, 1).T
            src, dst = torch.cat((i, j)), torch.cat((j, i))
            # Equal-parameter control sends only self-messages, retaining edge features and multiplicity.
            idx = torch.stack((dst if self.matched else src, dst))
            attrs = edge.flatten(0, 1).repeat(2, 1)
            for layer, norm in zip(self.convs, self.norms):
                flat = torch.cat([h.flatten(0, 1), h.new_zeros(1, H)], 0)
                dh = layer(flat, idx, edge_attr=attrs)[:-1].view(B, N, H)
                h = norm(h + F.silu(dh))
        if REVISION and self.use_state:
            posterior = self.state_refine(h).view(B, N, 2, 4)
            state = state + posterior
            h = h + 0.5 * self.state_proj(state.softmax(-1).flatten(2))
        h = h * v[..., None]
        node = self.node_gain(h) * v[..., None]
        a, b = (rowgather(h, k) for k in pair.unbind(-1))
        eh = self.pair_fusion(torch.cat([a + b, torch.abs(a - b), edge], -1)) * valid[..., None]
        inter = self.inter_gain(eh) * valid[..., None]
        ret = dict(
            h=h, eh=eh, node=node, inter=inter, state=state, valid=v, edge_valid=valid, pair=pair
        )
        if REVISION:
            impact = self.impact(h).float()
            gain = invgain(impact[..., 1], N_GAIN)
            risk = (impact[..., 2:] - impact.new_tensor([5.5, 4.0])).sigmoid()
            # Expected overlap gain and direct risks of the operation. No target at inference.
            cost = 0.16 * risk[..., 0] + 0.12 * risk[..., 1] if self.use_state else 0.0
            ret.update(impact=impact, safe_delta=(0.65 * gain - cost) * v)
        return ret

    def combine(self, z, bits):
        node = z["node"]
        edge = z["inter"]
        p = z["pair"]
        m, t = incidence(bits, p)
        if REVISION:
            # Padded edge indices are (0,0) and must not affect the pooling denominator.
            t = t * z["edge_valid"][:, None]
        count = m.sum(-1, keepdim=True)
        count_e = t.sum(-1, keepdim=True)
        hn = torch.bmm(m, z["h"].float()) / count.clamp_min(1.0).sqrt()
        he = torch.bmm(t, z["eh"].float()) / count_e.clamp_min(1.0).sqrt()
        ng = torch.bmm(m, invgain(node[:, :, :1], N_GAIN))
        eg = torch.bmm(t, invgain(edge[:, :, :1], E_GAIN))
        if not self.use_inter:
            eg = eg * 0
        base = ng + eg
        sums = torch.cat(
            (
                count / MAX_N,
                count_e / MAX_E,
                transform(ng, N_GAIN),
                transform(eg, E_GAIN),
                transform(base, M_GAIN),
            ),
            2,
        )
        joint = self.group_gain(torch.cat([hn, he, sums], -1))
        predicted = invgain(joint[:, :, 0], M_GAIN)
        return dict(
            count=count[:, :, 0],
            node_sum=ng[:, :, 0],
            edge_sum=eg[:, :, 0],
            pair_sum=base[:, :, 0],
            joint=joint,
            group=predicted,
        )

    def forward(self, x, edge, pair, n, e, sub):
        z = self.encode(x, edge, pair, n, e)
        z.update(self.combine(z, sub))
        return z


def graph_args(batch):
    return {k: batch[k] for k in ("x", "edge", "pair", "n", "e", "sub")}


def robust_regress(v, target, scale, valid):
    # Magnitude balancing prevents the overwhelmingly common zero-interaction pairs dominating.
    t = transform(target, scale).clamp(-6.0, 6.0)
    pred = v[..., 0].float()
    w = (0.45 + 0.55 * t.abs().clamp(max=2.0)) * valid
    err = F.smooth_l1_loss(pred, t, reduction="none", beta=0.5)
    significant = valid * (t.abs() > 0.10)
    cls = F.binary_cross_entropy_with_logits(
        v[..., 1].float(), (target > 0).float(), reduction="none"
    )
    return masked_mean(err, w) + 0.12 * masked_mean(cls, significant)


def impact_loss(net, z, b):
    # Exact change in foreground error divided by the edited area, plus soft
    # probabilities of a new false link or a break induced by this singleton.
    valid = z["valid"]
    delta = b["rewards"][:, 1 : 1 + MAX_N].float() - b["base"][:, None].float()
    area = b["x"][..., 1].float().expm1().clamp_min(1.0)
    purity = (-(delta[..., 7] + delta[..., 8]) / area).clamp(-1, 1)
    overlap = 0.5 * (delta[..., 1] + delta[..., 2])
    pred = z["impact"]
    pix = F.smooth_l1_loss(pred[..., 0].tanh(), purity, reduction="none", beta=0.45)
    reg = F.smooth_l1_loss(
        pred[..., 1], transform(overlap, N_GAIN).clamp(-6, 6), reduction="none", beta=0.5
    )
    loss = 0.27 * masked_mean(pix, valid) + 0.33 * masked_mean(reg, valid)
    if net.use_state:
        risk = torch.stack((delta[..., 4], -delta[..., 3]), -1).clamp(0, 1)
        logits = pred[..., 2:] - pred.new_tensor([5.5, 4.0])
        prob = F.binary_cross_entropy_with_logits(logits, risk, reduction="none")
        support = b["support"][:, None, [3, 1]] * valid[..., None]
        loss = loss + 0.20 * masked_mean(prob, support * (1 + 5.0 * risk))
    return loss


def graph_loss(net, z, b, extra=False):
    rewards = b["rewards"][:, :, 0].float()
    target = rewards - rewards[:, :1]
    singles = target[:, 1 : 1 + MAX_N]
    node = robust_regress(z["node"], singles, N_GAIN, z["valid"])
    edge = robust_regress(z["inter"], b["inter"], E_GAIN, z["edge_valid"])
    valid = mask_counts(b["s"], MAX_SETS)
    multi = valid & (z["count"] >= 3)
    joint = robust_regress(z["joint"], target, M_GAIN, multi)
    votes = b["votes"].float()
    weights = votes.new_tensor([[0.8, 2.0, 2.0, 0.5], [0.3, 2.0, 2.0, 1.0]])
    dist = votes / votes.sum(-1, keepdim=True).clamp_min(1)
    state = masked_mean(
        -(dist * weights * z["state"].float().log_softmax(-1)).sum(-1), votes.sum(-1) > 0
    )
    use = net.use_inter and not net.independent
    interaction_term = 0 if getattr(net, "remove_I", False) else 0.65 * edge
    objective = (
        node
        + (interaction_term + 0.7 * joint if use else 0)
        + (0.27 * state if net.use_state else 0)
    )
    if REVISION:
        objective = objective + impact_loss(net, z, b)
    if extra:
        return objective, torch.stack((node, edge, joint, state)).detach()
    return objective


class BudgetNet(nn.Module):
    def __init__(self, direct=False):
        super().__init__()
        self.direct = direct
        self.register_buffer("pmu", torch.zeros(1, 10, 1, 1))
        self.register_buffer("psd", torch.ones(1, 10, 1, 1))
        self.register_buffer("rmu", torch.zeros(20))
        self.register_buffer("rsd", torch.ones(20))
        self.register_buffer("cost", torch.ones(1))
        self.stem = nn.Sequential(
            nn.Conv2d(10, 16, 3, 2, 1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, 2, 1),
            nn.SiLU(),
        )
        self.shared = mlp(84, 96, 64, 0.16)
        self.pred = nn.Linear(64, 1 if direct else 8)
        self.decision = nn.Linear(64, 1)

    @torch.no_grad()
    def fit_norm(self, d):
        p, r = d["pre"].float(), d["raw"].float()
        self.pmu.copy_(p.mean((0, 2, 3), keepdim=True))
        self.psd.copy_(p.std((0, 2, 3), keepdim=True).clamp_min(0.001))
        self.rmu.copy_(r.mean(0))
        self.rsd.copy_(r.std(0).clamp_min(0.001))
        self.cost.copy_(d["labels"][:, 5].median())

    def forward(self, pre, raw):
        x = self.stem(((pre.float() - self.pmu) / self.psd).clamp(-5, 5))
        h = F.silu(
            self.shared(
                torch.cat(
                    (x.mean((2, 3)), x.amax((2, 3)), ((raw - self.rmu) / self.rsd).clamp(-5, 5)), 1
                )
            )
        )
        out = self.pred(h).float()
        if self.direct:
            return out
        return torch.cat(
            [
                out[:, :1] * 0.1,
                torch.sigmoid(out[:, 1:5] - 2.7),
                self.cost * torch.exp(out[:, 5:6].clamp(-1, 1)),
                out[:, 6:] * 0.1,
                self.decision(h) * 0.03,
            ],
            1,
        )


def budget_loss(net, pred, b, target_gain=None):
    y = b["labels"].float()
    if net.direct:
        if target_gain is None:
            target_gain = y[:, 0]
        return F.smooth_l1_loss(pred[:, 0] * 0.03, target_gain, beta=0.01) * 22
    err = F.smooth_l1_loss(pred[:, 0], y[:, 0], beta=0.04) * 10
    pp = pred[:, 1:5].float().clamp(1e-6, 1 - 1e-6)
    rates = -(pp.log() * y[:, 1:5] + torch.log1p(-pp) * (1 - y[:, 1:5]))
    rate = masked_mean(rates, b["support"][:, 1:5])
    cost = F.smooth_l1_loss(
        torch.log(pred[:, 5] / net.cost),
        torch.log(y[:, 5].clamp_min(0.001) / net.cost).clamp(-1, 1),
        beta=0.2,
    )
    overlap = F.smooth_l1_loss(pred[:, 6:8], y[:, 6:8], beta=0.04) * 10
    if target_gain is None:
        target_gain = y[:, 0]
    gain = F.smooth_l1_loss(pred[:, 8], target_gain, beta=0.01) * 22
    total = err + 0.6 * rate + 0.2 * cost + 0.35 * overlap + gain
    if REVISION:
        # Pairwise ordering within the mini-batch, no access to validation labels.
        a = ranking(pred) * net.cost
        diff = (a[:, None] - a[None, :]) / 0.008
        delta = target_gain[:, None] - target_gain[None, :]
        weights = (delta.abs() / 0.015).clamp(max=2.0)
        rank = masked_mean(F.softplus(-diff * delta.sign()), weights)
        total = total + 0.18 * rank
    return total


def ranking(pred):
    """Pre-only expected improvement per relative cost including gains and risks."""
    score = (
        pred[:, 8]
        + 0.04 * (pred[:, 1] - pred[:, 2])
        - 0.03 * (pred[:, 3] - pred[:, 4])
        + 0.06 * pred[:, 7]
    )
    if REVISION:
        score = (
            pred[:, 8]
            + 0.010 * (pred[:, 1] - pred[:, 2])
            - 0.006 * (pred[:, 3] - pred[:, 4])
            + 0.015 * pred[:, 7]
        )
    return score / pred[:, 5].clamp_min(0.01)


def utility_estimate(net, z, style="multi", mix=0.5):
    if style == "independent" or not net.use_inter or net.independent:
        return z["node_sum"]
    if style == "pair":
        return z["pair_sum"]
    return torch.where(z["count"] >= 3, (1 - mix) * z["pair_sum"] + mix * z["group"], z["pair_sum"])


def expected_gain(net, z, b, tau=0.005):
    ok = mask_counts(b["s"], MAX_SETS)
    utility = utility_estimate(net, z)
    prior = (utility / tau).masked_fill(~ok, -1e5).softmax(-1)
    real = b["rewards"][:, :, 0] - b["base"][:, :1]
    return (prior * real).sum(1)


def joint_loss(graph, budget, z, out, b):
    expected = expected_gain(graph, z, b)
    # Supervised conditional return and differentiable constrained value under a soft 50% quota.
    value_score = ranking(out) * budget.cost if REVISION else out[:, 8]
    pi = torch.sigmoid((value_score - value_score.detach().median()) / 0.008)
    value = (pi * expected).mean()
    return (
        graph_loss(graph, z, b)
        + 0.6 * budget_loss(budget, out, b, expected.detach())
        - 6.0 * value
        + 0.2 * (pi.mean() - 0.5) ** 2
    )

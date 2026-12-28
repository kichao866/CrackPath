"""Signed region graph. This file deliberately has no annotation or reference input."""

import cv2, numpy as np, itertools, math
from skimage.morphology import skeletonize

cv2.setNumThreads(0)
MAX_N = 14
MAX_E = 42
MAX_SETS = 112
PRE = 32


def skeleton_fields(a):
    s = skeletonize(a > 0).astype("uint8")
    deg = cv2.filter2D(s, cv2.CV_16S, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - s
    t = (s > 0) & (deg == 1)
    j = (s > 0) & (deg >= 3)
    dist = (
        cv2.distanceTransform((~t).astype("uint8"), cv2.DIST_L2, 3)
        if t.any()
        else np.full(s.shape, 512, np.float32)
    )
    skdist = (
        cv2.distanceTransform(1 - s, cv2.DIST_L2, 3)
        if s.any()
        else np.full(s.shape, 512, np.float32)
    )
    return s, t.astype("uint8"), j.astype("uint8"), dist, skdist


def entropy(p):
    p = np.clip(p, 1.0e-6, 1.0 - 1.0e-6)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def budget_inputs(lowres, p0, summary, threshold):
    # Palette, structure and probability features visible before restoration.
    gray = cv2.cvtColor(lowres, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    x = cv2.resize(gray, (PRE, PRE), interpolation=cv2.INTER_AREA)
    localstd = np.sqrt(
        np.maximum(0, cv2.resize(gray**2, (PRE, PRE), interpolation=cv2.INTER_AREA) - x * x)
    )
    p = p0.astype(np.float32) / 255.0
    ent = entropy(p)
    avg = p.reshape(PRE, 16, PRE, 16).mean((1, 3))
    top = p.reshape(PRE, 16, PRE, 16).max((1, 3))
    unc = cv2.resize(ent, (PRE, PRE), interpolation=cv2.INTER_AREA)
    binary = (p0 >= threshold).astype("uint8")
    n, l, st, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    area = st[1:, 4]
    salient = np.count_nonzero(area > 8)
    avg_ext = cv2.resize(binary.astype(np.float32), (PRE, PRE), interpolation=cv2.INTER_AREA)
    gradients = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    prior = np.stack(
        (x, localstd, avg, top, unc, avg_ext)
        + tuple(cv2.resize(f, (PRE, PRE), interpolation=cv2.INTER_LINEAR) for f in summary)
    )
    blocks = ent.reshape(8, 64, 8, 64).mean((1, 3))
    scalars = np.float32(
        [
            gray.mean(),
            gray.std(),
            gradients.mean(),
            gradients.std(),
            localstd.mean(),
            localstd.max(),
            p.mean(),
            p.std(),
            p.max(),
            ent.mean(),
            np.sort(blocks.ravel())[-4:].mean(),
            (1 - np.maximum(p, 1 - p)).mean(),
            (p * (1 - p)).mean(),
            avg_ext.mean(),
            np.log1p(salient),
            np.log1p(area.max(initial=0)),
            (p > 0.25).mean(),
            (p > 0.75).mean(),
            np.mean(ent[p > 0.10]) if (p > 0.10).any() else 0,
            threshold / 255.0,
        ]
    )
    return prior.astype(np.float32), scalars


def choose_ops(a, b, fs0, fs1):
    comps = []
    labels = []
    for sign, (x, y) in enumerate([(b, a), (a, b)]):
        n, l, st, c = cv2.connectedComponentsWithStats(x & (1 - y), connectivity=8)
        labels.append(l)
        if n == 1:
            continue
        endpoint_dist = fs0[3] if sign == 0 else fs1[3]
        for k in np.argsort(-st[1:, 4], kind="stable")[: MAX_N * 3] + 1:
            x0, y0, w, h, area = st[k].tolist()
            cx, cy = c[k]
            near = float(endpoint_dist[int(cy), int(cx)])
            if area < 2 and near > 3:
                continue
            priority = (area**0.72) * (1.0 + 2.5 * math.exp(-near / 7.0))
            comps.append((priority, sign, k, x0, y0, w, h, area, cx, cy))
    comps.sort(key=lambda z: -z[0])
    ops = np.zeros(a.shape, np.int32)
    info = []
    for i, (priority, sign, k, x, y, w, h, area, cx, cy) in enumerate(comps[:MAX_N]):
        ys, xs = np.nonzero(labels[sign][y : y + h, x : x + w] == k)
        ys += y
        xs += x
        ops[ys, xs] = i + 1
        info.append((1 - 2 * sign, x, y, w, h, area, cx, cy, xs, ys))
    return ops, info


def node_attributes(info, gray, p, q, f, g, fs0, fs1, c0, c1, th):
    values = []
    meta = []
    for sign, x, y, w, h, area, cx, cy, xs, ys in info:
        a = xs - cx
        b = ys - cy
        u = (a * a - b * b).mean()
        v = 2 * (a * b).mean()
        alpha = 0.5 * math.atan2(v, u)
        elong = math.hypot(u, v) / max(0.01, (a * a + b * b).mean())
        N = [
            sign,
            np.log1p(area),
            w / 128.0,
            h / 128.0,
            cx / 512.0,
            cy / 512.0,
            area / (w * h),
            math.cos(2 * alpha),
            math.sin(2 * alpha),
            elong,
        ]
        pp = p[ys, xs]
        qq = q[ys, xs]
        gg = gray[ys, xs]
        diff = qq - pp
        N += [
            pp.mean(),
            qq.mean(),
            diff.mean(),
            pp.std(),
            qq.std(),
            gg.mean(),
            gg.std(),
            (pp - th).mean(),
            (qq - th).mean(),
            np.abs(diff).max(),
        ]
        for rad in (6, 20):
            sy = slice(max(0, int(cy) - rad), int(cy) + rad + 1)
            sx = slice(max(0, int(cx) - rad), int(cx) + rad + 1)
            gp = gray[sy, sx]
            pv = p[sy, sx]
            qv = q[sy, sx]
            N += [
                gp.mean(),
                gp.std(),
                gp.mean() - gg.mean(),
                pv.mean(),
                qv.mean(),
                pv.std(),
                qv.std(),
                np.abs(pv - qv).mean(),
            ]
        layers = []
        sknear = []
        for fs, cc, latent in [(fs0, c0, f), (fs1, c1, g)]:
            sk, tip, junc, dist, skdist = fs
            sy = slice(max(0, y - 2), y + h + 2)
            sx = slice(max(0, x - 2), x + w + 2)
            region = np.zeros(cc[sy, sx].shape, "uint8")
            region[ys - sy.start, xs - sx.start] = 1
            rim = cv2.dilate(region, np.ones((5, 5), "uint8"))
            adjacent = set(int(o) for o in np.unique(cc[sy, sx][rim > 0]) if o)
            near = float(dist[ys, xs].min())
            close = float(skdist[ys, xs].min())
            N += [
                sk[ys, xs].mean(),
                np.log1p(near),
                np.log1p(close),
                int((rim * tip[sy, sx]).sum()),
                int((rim * junc[sy, sx]).sum()),
                len(adjacent),
            ]
            N += latent[:, int(cy) // 32, int(cx) // 32].tolist()
            layers.append(adjacent)
            sknear.append(near)
        meta.append((cx, cy, w, h, alpha, sign, layers, sknear, area))
        values.append(N)
    return np.float32(values).reshape(-1, 56), meta


def edge_attributes(meta):
    pairs = []
    ranks = [[] for _ in meta]
    lookup = {}
    for i, j in itertools.combinations(range(len(meta)), 2):
        x, y, w, h, a, s, c, tip, n = meta[i]
        xx, yy, ww, hh, b, t, d, end, m = meta[j]
        dx = xx - x
        dy = yy - y
        dist = math.hypot(dx, dy)
        gap = math.hypot(max(0.0, abs(dx) - 0.5 * (w + ww)), max(0.0, abs(dy) - 0.5 * (h + hh)))
        theta = math.atan2(dy, dx)
        align = abs(math.cos(a - b))
        along = 0.5 * (abs(math.cos(a - theta)) + abs(math.cos(b - theta)))
        same0 = bool(c[0] & d[0])
        same1 = bool(c[1] & d[1])
        endpoints = min(tip[0] + end[0], tip[1] + end[1])
        rank = (1 + gap + 0.2 * dist) / (
            1
            + 0.35 * align
            + 0.5 * along
            + 0.7 * (same0 or same1)
            + 0.35 * math.exp(-endpoints / 15.0)
        )
        feat = [
            dist / 128.0,
            gap / 128.0,
            math.cos(2 * theta),
            math.sin(2 * theta),
            align,
            along,
            s * t,
            (s + t) / 2,
            same0,
            same1,
            np.log1p(endpoints),
            min(n, m) / max(n, m),
            math.log1p(n + m),
            math.exp(-gap / 16),
        ]
        ranks[i].append((rank, j))
        ranks[j].append((rank, i))
        lookup[(i, j)] = (rank, feat)
    for i, r in enumerate(ranks):
        for rank, j in sorted(r)[:3]:
            if rank < 110 or len(r) < 4:
                pairs.append((min(i, j), max(i, j)))
    pairs = sorted(set(pairs), key=lambda ij: (lookup[ij][0], ij))[:MAX_E]
    return np.int64(pairs).reshape(-1, 2), np.float32([lookup[ij][1] for ij in pairs]).reshape(
        -1, 14
    )


def subsets(n, pairs, signs):
    singles = [1 << i for i in range(n)]
    edges = [(1 << int(i)) | (1 << int(j)) for i, j in pairs]
    sets = [0] + singles + edges
    if not n:
        return np.int32(sets)
    # Include complete combination, all additions/removals, then connected subsets and ranked prefixes.
    extras = [(1 << n) - 1] + [sum(1 << i for i, v in enumerate(signs) if v == z) for z in [1, -1]]
    adj = [set() for i in range(n)]
    for a, b in pairs.tolist():
        adj[a].add(b)
        adj[b].add(a)
    extras += [
        sum(1 << j for j in (neighbors | {i}))
        for i, neighbors in enumerate(adj)
        if len(neighbors) >= 2
    ]
    extras += [(1 << i) - 1 for i in range(3, n)]
    for i, neighbors in enumerate(adj):
        for a, b in itertools.combinations(sorted(neighbors), 2):
            extras.append((1 << i) + (1 << a) + (1 << b))
    for a, b in itertools.combinations(edges, 2):
        if not (a & b):
            extras.append(a | b)
    for m in extras:
        if len(sets) >= MAX_SETS:
            break
        if m not in sets and m.bit_count() >= 3:
            sets.append(m)
    return np.int32(sets)


def make_graph(p0, p1, f0, f1, lr, thr):
    a = (p0 >= thr).astype("uint8")
    b = (p1 >= thr).astype("uint8")
    p = p0.astype("float32") / 255.0
    q = p1.astype("float32") / 255.0
    gray = (
        cv2.resize(
            cv2.cvtColor(lr, cv2.COLOR_RGB2GRAY), (512, 512), interpolation=cv2.INTER_CUBIC
        ).astype(np.float32)
        / 255.0
    )
    fs0 = skeleton_fields(a)
    fs1 = skeleton_fields(b)
    c0 = cv2.connectedComponents(a, connectivity=8)[1]
    c1 = cv2.connectedComponents(b, connectivity=8)[1]
    ops, info = choose_ops(a, b, fs0, fs1)
    nodes, meta = node_attributes(info, gray, p, q, f0, f1, fs0, fs1, c0, c1, thr / 255.0)
    pairs, edges = edge_attributes(meta)
    comb = subsets(len(info), pairs, nodes[:, 0])
    return dict(nodes=nodes, edges=edges, pairs=pairs, sets=comb), ops, a, b


def apply(a, ops, bitset):
    flags = np.array([0] + [(int(bitset) >> i) & 1 for i in range(MAX_N)], dtype="uint8")
    return a ^ flags[ops]


def geometric(a, b, r=18):
    # Repair a short gap by matching two facing endpoints from distinct CCs.
    s, t, *_ = skeleton_fields(a)
    yy, xx = np.nonzero(t)
    if len(yy) < 2:
        return a.copy()
    from scipy.spatial import cKDTree

    coords = np.stack([xx, yy], 1)
    n, c = cv2.connectedComponents(a, connectivity=8)
    extra = a.copy()
    directions = {}

    def tangent(i):
        if i in directions:
            return directions[i]
        x, y = coords[i]
        y0 = max(0, y - 8)
        x0 = max(0, x - 8)
        yv, xv = np.nonzero(s[y0 : y + 9, x0 : x + 9] * (c[y0 : y + 9, x0 : x + 9] == c[y, x]))
        v = np.array([x - x0 - xv.mean(), y - y0 - yv.mean()])
        v = v / max(1, np.linalg.norm(v))
        directions[i] = v
        return v

    used = set()
    candidates = cKDTree(coords).query_pairs(r, output_type="ndarray")
    if not len(candidates):
        return a.copy()
    dif = coords[candidates[:, 1]] - coords[candidates[:, 0]]
    dis = np.linalg.norm(dif, axis=1)
    for k in np.argsort(dis, kind="stable"):
        i, j = candidates[k]
        x, y = coords[i]
        u, v = coords[j]
        if c[y, x] == c[v, u] or i in used or j in used:
            continue
        chord = dif[k] / dis[k]
        if tangent(i) @ chord > 0.55 and tangent(j) @ (-chord) > 0.55:
            cv2.line(extra, (x, y), (u, v), 1, 2)
            used.update((i, j))
    return extra

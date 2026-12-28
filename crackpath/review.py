"""Exact review covers computed from two binary masks. All indices start at zero."""

from functools import lru_cache
import cv2
import numpy as np

DISC = np.uint8(np.sum((np.indices((9, 9)) - 4) ** 2, axis=0) <= 16)
EL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
OFFSETS = sorted(
    (i * i + j * j, i, j) for i in range(-4, 5) for j in range(-4, 5) if i * i + j * j <= 16
)


def bits(x):
    x = int(x)
    while x:
        a = x & -x
        yield a.bit_length() - 1
        x -= a


def minimum(graph, must):
    """Exact vertex cover with self-loops and forced sites. Ties by unsigned bit mask."""
    g = list(map(int, graph))
    n = len(g)
    must = int(must)
    assert 0 <= must < 1 << n
    for i, s in enumerate(g):
        if s >> i & 1:
            must |= 1 << i

    @lru_cache(None)
    def optimum(mask):
        active = [i for i in bits(mask) if g[i] & mask]
        if not active:
            return 0
        reduced = sum(1 << i for i in active)
        if mask != reduced:
            return optimum(reduced)
        # Decompose a disconnected graph before branching.
        v = max(active, key=lambda i: (g[i] & mask).bit_count())
        done = 0
        q = 1 << v
        while q:
            a = q & -q
            done |= a
            q = ((q ^ a) | g[a.bit_length() - 1]) & mask & ~done
        if done != mask:
            return optimum(done) | optimum(mask ^ done)
        # Every cover either contains v or contains all of its neighbours.
        x = 1 << v
        y = g[v] & mask
        a = x | optimum(mask ^ x)
        b = y | optimum(mask & ~(x | y))
        return min(a, b, key=lambda s: (s.bit_count(), s))

    ans = must | optimum(((1 << n) - 1) ^ must)
    optimum.cache_clear()
    assert all((ans >> i & 1) or not s & ~ans for i, s in enumerate(g))
    return ans


def board(shape, rows=8, cols=8):
    h, w = shape
    assert rows >= 1 and cols >= 1 and rows * cols <= 64 and h * w > 0
    return np.int32((np.arange(h) * rows // h)[:, None] * cols + np.arange(w) * cols // w)


def cells(labels):
    return sum(1 << int(x) for x in np.unique(labels))


def raster(a):
    n, label = cv2.connectedComponents(a, connectivity=8)
    anchor = label.ravel().copy()
    pos = np.flatnonzero(cv2.dilate(a, DISC) & (1 - a))
    src = np.pad(label, 4).ravel()
    w = a.shape[1]
    y, x = np.divmod(pos, w)
    at = (y + 4) * (w + 8) + x + 4
    for _, i, j in OFFSETS[1:]:
        if not len(pos):
            break
        values = src[at + i * (w + 8) + j]
        active = values == 0
        anchor[pos] = values
        at = at[active]
        pos = pos[active]
    assert not len(pos)
    return anchor, cv2.dilate(a, EL)


def conflicts(left, right, grid, n):
    """A link under left is absent under right. Track labels, with zero treated as unmatched."""
    out = [0] * n
    ix = np.flatnonzero(left)
    if not len(ix):
        return out
    radix = int(right.max()) + 1
    k = (left[ix].astype(np.int64) * radix + right[ix]) * n + grid.ravel()[ix]
    keys, count = np.unique(k, return_counts=True)
    current = -1
    prev = -1
    other = this = 0
    for key, num in zip(keys.tolist(), count.tolist(), strict=True):
        z, i = divmod(key, n)
        a, b = divmod(z, radix)
        if a != current:
            current = a
            prev = -1
            other = this = 0
        if prev != b or b == 0:
            other |= this
            this = 0
            prev = b
        hit = 1 << i
        if b == 0 and num > 1:
            out[i] |= hit
        out[i] |= other
        for j in bits(other):
            out[j] |= hit
        this |= hit
    return out


def difference(a, m, grid, n):
    before, old = raster(a)
    after, new = raster(m)
    plus = conflicts(after, before, grid, n)
    minus = conflicts(before, after, grid, n)
    return (
        plus,
        minus,
        cells(grid[old > new]),
        cells(grid[m != a]),
        cells(grid[cv2.dilate(m ^ a, DISC) > 0]),
    )


def failures(graph, loss, cover):
    return bool(
        loss & ~cover or any(s & ~cover for j, s in enumerate(graph) if not (cover >> j & 1))
    )


def decision(values):
    plus, minus, loss, changed, margin = values
    g = [int(x) | int(y) for x, y in zip(plus, minus, strict=True)]
    forced = int(loss) | sum((v >> i & 1) << i for i, v in enumerate(g))
    selected = minimum(g, forced)
    links = minimum(plus, 0)
    assert links.bit_count() <= selected.bit_count() and not failures(g, loss, selected)
    return dict(
        selected=selected,
        links=links,
        forced=forced,
        loss=int(loss),
        changed=int(changed),
        margin=int(margin),
        naive_fails=int(failures(g, loss, changed)),
        margin_fails=int(failures(g, loss, margin)),
    )


def inspect(a, m, rows=8, cols=8, native=False):
    assert (
        a.shape == m.shape
        and a.ndim == 2
        and min(a.shape) > 0
        and rows > 0
        and cols > 0
        and rows * cols <= 64
    )
    assert a.dtype == m.dtype == np.uint8 and max(a.max(), m.max()) <= 1
    if native:
        from _inspection import compare

        values = compare(a, m, rows, cols)
    else:
        values = difference(a, m, board(a.shape, rows, cols), rows * cols)
    return decision(values), values

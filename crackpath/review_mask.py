"""The edit-inclusive cover reported in the paper, with no reference input."""

import numpy as np
from .review import bits, board, difference, minimum


def locate(before, after, grid_size=8):
    """Return the exact block overlay and the two cover sizes for binary masks."""
    a, m = (np.ascontiguousarray(x > 0, dtype=np.uint8) for x in (before, after))
    if a.ndim != 2 or m.shape != a.shape or not 1 <= grid_size <= 8:
        raise ValueError("Use two same-size binary masks and a grid size from 1 to 8")
    grid = board(a.shape, grid_size, grid_size)
    gains, losses, uncovered, edited, margin = difference(a, m, grid, grid_size**2)
    edges = [x | y for x, y in zip(gains, losses)]
    smallest = minimum(edges, uncovered)
    visible = minimum(edges, uncovered | edited)
    cells = list(bits(visible))
    return np.isin(grid, cells), dict(
        grid=grid_size,
        review_blocks=cells,
        minimum_blocks=list(bits(smallest)),
        edited_blocks=list(bits(edited)),
        lost_coverage_blocks=list(bits(uncovered)),
        margin_blocks=list(bits(margin)),
    )

"""Overlapping 128-pixel tiles and tapered stitching on the fourfold grid."""

import cv2
import numpy as np


def offsets(length, size, stride):
    a = list(range(0, max(1, length - size + 1), stride))
    if a[-1] + size < length:
        a.append(length - size)
    return a


def tiles(lr, stride=112):
    h, w = lr.shape[:2]
    lr = cv2.copyMakeBorder(lr, 0, max(0, 128 - h), 0, max(0, 128 - w), cv2.BORDER_REFLECT_101)
    locations = [
        (y, x) for y in offsets(lr.shape[0], 128, stride) for x in offsets(lr.shape[1], 128, stride)
    ]
    return np.stack([lr[y : y + 128, x : x + 128] for y, x in locations]), locations


def stitch(maps, locations, target_shape):
    h, w = target_shape
    ph, pw = max(h, 512, 4 * max(y for y, x in locations) + 512), max(
        w, 512, 4 * max(x for y, x in locations) + 512
    )
    y = np.linspace(-1, 1, 512, dtype=np.float32)
    weight = np.minimum(1.0, (1 - np.abs(y)) * 8.0).clip(0.05, 1.0)
    win = np.outer(weight, weight)
    weighted = np.zeros((ph, pw), np.float32)
    votes = np.zeros_like(weighted)
    for a, (y, x) in zip(maps, locations):
        y *= 4
        x *= 4
        weighted[y : y + 512, x : x + 512] += a * win
        votes[y : y + 512, x : x + 512] += win
    assert np.all(votes[:h, :w] > 0)
    return np.rint(weighted[:h, :w] / votes[:h, :w]).clip(0, 255).astype("uint8")

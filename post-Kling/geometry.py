"""Planar YUV transforms and measured camera paths for the approved takes."""

from pathlib import Path

import numpy as np
from PIL import Image


def track(name):
    return np.loadtxt(Path(__file__).parent / "tracks" / (name + ".csv"), delimiter=",")


def planes(frame):
    h = frame.shape[0] * 2 // 3
    w = frame.shape[1]
    return (
        frame[:h],
        frame[h : h + h // 4].reshape(h // 2, w // 2),
        frame[h + h // 4 :].reshape(h // 2, w // 2),
    )


def resize(frame, transform=(1, 0, 0)):
    # Inverse of a small camera move in source pixel coordinates.
    h = frame.shape[0] * 2 // 3
    w = frame.shape[1]
    scale, dx, dy = transform
    x, y = -dx / scale, -dy / scale
    right, bottom = (w - dx) / scale, (h - dy) / scale
    assert min(x, y, w - right, h - bottom) > -0.0001, (x, y, right, bottom)
    chunks = []
    for j, ar in enumerate(planes(frame)):
        step = 2 if j else 1
        box = (
            max(0, x / step),
            max(0, y / step),
            min(ar.shape[1], right / step),
            min(ar.shape[0], bottom / step),
        )
        chunks.append(
            Image.fromarray(ar)
            .resize((1920 // step, 1080 // step), Image.Resampling.LANCZOS, box=box)
            .tobytes()
        )
    return b"".join(chunks)


def camera(measurements):
    transforms = [(1.0, 0.0, 0.0)]
    for ds, tx, ty, _ in measurements:
        s, x, y = transforms[-1]
        transforms.append(((1 + ds) * s, (1 + ds) * x + tx, (1 + ds) * y + ty))
    return np.array(transforms)


def xf(tr, n, target):
    a, b, c = tr[n]
    s, x, y = target
    z = s / a
    return z, x - b * z, y - c * z


def pos(tr, t):
    a = int(t)
    return tr[a] + (tr[a + 1] - tr[a]) * (t - a)

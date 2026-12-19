"""Recover camera and landmark measurements from decoded source planes.

The renderer reads the saved CSVs. These routines support analysis of new takes
without modifying those measurements.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from geometry import camera, xf
from PIL import Image
from scipy.ndimage import uniform_filter
from scipy.signal import fftconvolve


def measure(b, f, x, y, r=24, s=80):
    x, y = round(x), round(y)
    p = b[y - r : y + r + 1, x - r : x + r + 1]
    x0 = max(0, x - r - s)
    y0 = max(0, y - r - s)
    a = f[y0 : y + r + 1 + s, x0 : x + r + 1 + s]
    k = r * 2 + 1
    corr = fftconvolve(a, (p - p.mean())[::-1, ::-1], mode="valid")
    norm = (
        np.sqrt(np.maximum(1, uniform_filter(a * a, k) - uniform_filter(a, k) ** 2))[
            r:-r, r:-r
        ]
        * k
        * k
        * p.std()
    )
    q = corr / norm
    yy, xx = np.unravel_index(np.argmax(q), q.shape)

    def off(v, i):
        if i == 0 or i >= len(v) - 1:
            return 0
        return (v[i + 1] - v[i - 1]) / (2 * (2 * v[i] - v[i - 1] - v[i + 1]) + 1e-6)

    return [
        x0 + xx + r + off(q[yy, :], xx) - x,
        y0 + yy + r + off(q[:, xx], yy) - y,
        q[yy, xx],
    ]


def match(a, b):
    # Fit a uniform scale and a shift from patches of the stationary set.
    p = []
    for y in (70, 204, 356, 511, 636):
        for x in (72, 275, 470, 680, 890, 1114, 1200):
            if a.shape[1] == 1280:
                xx, yy = x, y
                dx, dy, score = measure(a, b, x, y, 19, 18)
            else:
                xx, yy = round(1.5 * x), round(1.5 * y)
                dx, dy, score = measure(a, b, xx, yy, 24, 21)
            if score > 0.87:
                p.append((xx, yy, dx, dy))
    p = np.array(p)
    for k in range(3):
        x, y, dx, dy = p.T
        X = x - x.mean()
        Y = y - y.mean()
        scale = (X @ dx + Y @ dy) / (X @ X + Y @ Y)
        tx = dx.mean() - scale * x.mean()
        ty = dy.mean() - scale * y.mean()
        distance = np.hypot(dx - tx - scale * x, dy - ty - scale * y)
        p = p[distance < max(0.4, 2 * np.median(distance))]
    return scale, tx, ty, len(p)


def motion(raw):
    """Fit scale and translation from one YUV420 frame to the next."""
    frames = raw[:, : raw.shape[1] * 2 // 3]

    def pair(i):
        return match(frames[i].astype("f"), frames[i + 1].astype("f"))

    with ThreadPoolExecutor(4) as pool:
        return np.array(list(pool.map(pair, range(len(frames) - 1))))


def hands(r, measurements):
    tr = camera(measurements)
    tr[179:] = tr[179].copy()

    def shift(i):
        s, x, y = tr[i]
        return s, x, y

    a = Image.fromarray(r[0, :1080])
    pts = [
        (714, 710),
        (816, 710),
        (754, 797),
        (835, 831),
        (1020, 814),
        (1190, 760),
        (1222, 625),
        (1097, 570),
        (925, 540),
    ]

    def estimate(i):
        s, x, y = shift(i)
        b = Image.fromarray(r[i, :1080]).resize(
            (740, 480),
            Image.Resampling.LANCZOS,
            box=(620 * s + x, 428 * s + y, 1360 * s + x, 908 * s + y),
        )
        u = np.asarray(a.crop((620, 428, 1360, 908)), dtype="f")
        v = np.asarray(b, dtype="f")
        return np.array([measure(u, v, xx - 620, yy - 428, 22, 28) for xx, yy in pts])

    with ThreadPoolExecutor(4) as pool:
        measurements = np.array(list(pool.map(estimate, range(181))))
    return measurements[:180, :7, :2].reshape(180, -1)


def fit_workshop(r, measurements):
    ref = 188
    v = r[:, :1080]
    tr = camera(measurements)

    def fit(i):
        a, b, c = xf(tr, ref, tr[i])
        m = Image.fromarray(v[ref]).resize(
            (1920, 1080),
            Image.Resampling.LANCZOS,
            box=(-b / a, -c / a, (1920 - b) / a, (1080 - c) / a),
        )
        s, x, y, n = match(np.array(m, dtype="f"), v[i].astype("f"))
        return ((1 + s) * a, (1 + s) * b + x, (1 + s) * c + y, n)

    with ThreadPoolExecutor(4) as pool:
        return np.array(list(pool.map(fit, range(177))))[:, :3]


def kick_zoom(grayscale):
    first = grayscale[0]

    def scale(n):
        f = grayscale[n]
        return np.median(
            [
                measure(first, f, x, y, 20, 55)[0] / x
                for x, y in [
                    (751, 110),
                    (1081, 166),
                    (1189, 197),
                    (1212, 72),
                    (1177, 652),
                ]
            ]
        )

    return np.array([scale(i) for i in range(145)])

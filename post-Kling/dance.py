"""Retiming recipes for the tap lesson and the robot kick line."""

import csv

import numpy as np
from geometry import planes, track
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from render_animation import ROOT


def tap(raw, make):
    taps = [10, 31, 52, 72, 93, 114, 134, 155]
    src = [0, 2, 5, 9, 12, 14, 16, 18, 20, 21]
    for i, t in enumerate(taps[:-1]):
        assert len(src) == t
        base = 0 if i < 4 else 60
        step = [22, 24, 26, 28, 31, 36, 42, 46, 48, 50, 52, 54, 56]
        if i in (1, 4, 6):
            step[8] = 48
        if i in (2, 5):
            step[3:6] = [30, 34, 40]
        src.extend([base + j for j in step])
        rem = taps[i + 1] - len(src)
        if i == 6:
            seq = [119, 124, 129, 134, 137, 140, 142, 143]
        elif i == 3:
            seq = [59, 62, 66, 71, 74, 78, 80, 81]
        else:
            seq = [base + j for j in (1, 5, 9, 12, 14, 18, 20, 21)]
        if rem == 7:
            seq.pop(1)
        src += seq
    assert len(src) == 155
    src += [144, 146, 148, 150, 152, 154, 158, 162, 168]
    assert len(src) == 164 and [src[t] for t in taps] == [22] * 4 + [82] * 3 + [144]

    def frame(i):
        n = src[i]
        zoom = 48 + 120 * i / 163
        ratio = min(1, (1 + 0.000479 * n) / (1 + 0.000479 * zoom))
        chunks = []
        for plane in planes(raw[n]):
            h, w = plane.shape
            chunks.append(
                Image.fromarray(plane)
                .resize(
                    (w * 3 // 2, h * 3 // 2),
                    Image.Resampling.LANCZOS,
                    box=(w * (1 - ratio), 0, w, h * ratio),
                )
                .tobytes()
            )
        return b"".join(chunks)

    make(6, frame)


def kicks(raw, make):
    # Frame indices from the project music grid.
    with open(ROOT / "Kling-07/Kick-timing.csv") as f:
        rows = list(csv.reader(f))[1:]
    peaks = [int(r[2]) for r in rows]
    resets = [int(r[5]) for r in rows[:-1]]
    sc = gaussian_filter1d(track("07.2-zoom"), 1)
    sc = np.clip(sc, 0, 0.0385)
    # Choose distinct poses where available, keeping the take's original final hold.
    rb = [0, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    de = rb[:]
    for j, t in enumerate(peaks[1:], 1):
        a = resets[j - 1]
        assert len(rb) == a + 1
        start = [0, 34, 56, 56, 56, 74, 74, 94, 94, 94, 116][j]
        rise = {
            34: [25, 29, 31, 32, 34],
            56: [46, 50, 52, 54, 56],
            74: [66, 69, 70, 72, 74],
            94: [86, 90, 92, 94, 96],
            116: [106, 109, 111, 114, 116],
        }[start]
        if t - a == 6:
            rise = [rise[0]] + rise
        rb.extend(rise)
        if j == 1:
            de.extend([25, 32, 36, 40, 42])
        else:
            de.extend(([30] if t - a == 6 else []) + [31, 32, 34, 40, 42])
        assert len(rb) == len(de) == t + 1
        if j == 10:
            rb.extend([*range(117, 129), 131, 133, 135, 137, 139, 141, 143, 144])
            de.extend(rb[-20:])
            break
        lower = {
            34: [36, 38, 39, 40, 42],
            56: [57, 58, 59, 60, 62],
            74: [76, 78, 79, 80, 82],
            94: [97, 99, 101, 102, 104],
        }[start]
        if resets[j] - t == 6:
            lower.insert(1, lower[0] + 1)
        rb.extend(lower)
        de.extend(([44] if resets[j] - t == 6 else []) + [43, 44, 40, 34, 30])
    assert len(rb) == len(de) == 129
    # Give the reindeer a clean rise and reset separately from the faster robot legs.
    # Reframe each pass against the fixed stage so the camera never jumps backwards.
    frames = memoryview(raw).cast("B")
    size = 1280 * 720 * 3 // 2

    def newscale(i):
        f = np.clip((i - 8) / 109, 0, 1)
        return 0.0017 + 0.037 * f

    z = np.array(
        [
            max(newscale(i), sc[r], sc[deer_frame])
            for i, (r, deer_frame) in enumerate(zip(rb, de))
        ]
    )
    z = np.maximum.accumulate(z)

    # The join runs through the stationary red curtain, between nose and boot.
    def plane_mask(w, h):
        y, x = np.ogrid[0:h, 0:w]
        edge = np.interp(
            y * 720 / h,
            [0, 300, 361, 388, 440, 495, 720],
            [615, 615, 615, 592, 592, 612, 612],
        )
        feather = np.interp(
            y * 720 / h, [0, 304, 350, 448, 490, 620, 720], [18, 12, 4, 3, 14, 14, 30]
        )
        return Image.fromarray(
            np.uint8(255 * np.clip(0.5 + (edge - x * 1280 / w) / feather, 0, 1))
        )

    masks = [plane_mask(1920, 1080), plane_mask(960, 540)]

    def sample(i):
        r, deer_frame = rb[i], de[i]
        if i == 108:
            deer_frame = r
        acc = bytearray()
        for idx, (w, h, off) in enumerate(
            [(1280, 720, 0), (640, 360, 921600), (640, 360, 1152000)]
        ):

            def take(n):
                pos = size * n + off
                img = Image.frombytes("L", (w, h), frames[pos : pos + w * h])
                ratio = min(1, (1 + sc[n]) / (1 + z[i]))
                return img.resize(
                    (w * 3 // 2, h * 3 // 2),
                    Image.Resampling.LANCZOS,
                    box=(0, 0, w * ratio, h * ratio),
                )

            dst = take(r)
            if deer_frame != r:
                dst.paste(take(deer_frame), mask=masks[min(1, idx)])
            acc.extend(dst.tobytes())
        return acc

    make(7, sample)

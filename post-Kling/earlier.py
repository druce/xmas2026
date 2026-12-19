"""Earlier Kling recipes for comparing edits. The approved cut uses scenes.py.

Each recipe accepts decoded YUV420 frames and the same make(index, frame)
callback as the current cut. The tracking helpers operate on the earlier takes.
"""

import numpy as np
from geometry import camera, planes, pos, resize, xf
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import least_squares


def first_payroll(raw, make):
    # Keep the locked setup, then play the camera move at native speed.
    # Bypass the early look-away. Put the synchronized bow on the vocal.
    indices = [
        *range(166),
        *[
            167,
            169,
            172,
            194,
            218,
            224,
            229,
            234,
            239,
            242,
            245,
            247,
            249,
            251,
            253,
            255,
        ],
        *range(256, 311),
    ]
    assert len(indices) == 237

    def frame(i):
        if 269 <= i <= 305:
            # Slip the stationary reindeer separately so the turn and bow share the beat.
            n = indices[i - 100]
            m = round(
                np.interp(
                    i,
                    [
                        269,
                        270,
                        271,
                        272,
                        273,
                        274,
                        275,
                        276,
                        277,
                        278,
                        279,
                        280,
                        281,
                        282,
                        283,
                        285,
                        305,
                    ],
                    [
                        195,
                        199,
                        201,
                        203,
                        205,
                        207,
                        209,
                        211,
                        216,
                        256,
                        263,
                        268,
                        273,
                        277,
                        280,
                        283,
                        291,
                    ],
                )
            )
            out = raw[n].copy()
            for j, (a, b) in enumerate(zip(planes(out), planes(raw[m]))):
                k = 1 if j == 0 else 2
                yy, xx = np.ogrid[520 // k : 922 // k, 832 // k : 1184 // k]
                f = np.minimum(
                    np.clip((176 - abs(xx * k - 1008)) / 31, 0, 1),
                    np.clip((201 - abs(yy * k - 721)) / 32, 0, 1),
                )
                f = f * f * (3 - 2 * f)
                sl = np.s_[520 // k : 922 // k, 832 // k : 1184 // k]
                a[sl] = np.rint(a[sl] * (1 - f) + b[sl] * f)
            return out.tobytes()
        if i >= 165:
            return raw[indices[i - 100]].tobytes()
        t = i * 65 / 165
        a = int(t)
        return Image.blend(
            Image.fromarray(raw[a]), Image.fromarray(raw[a + 1]), t - a
        ).tobytes()

    make(5, frame)


def first_mask(raw, make):
    def frame(i):
        if i < 27:
            t = i * 17 / 27
            a = int(t)
            return resize(
                np.asarray(
                    Image.blend(
                        Image.fromarray(raw[a]), Image.fromarray(raw[a + 1]), t - a
                    )
                )
            )
        n = round(np.interp(i, [27, 33, 36, 42, 80], [17, 25, 31, 38, 76]))
        return resize(raw[n])

    make(12, frame)


def first_workshop(raw, measurements, make):
    tr = camera(measurements)

    # Keep the hats bowed through 39. First full red stare at 40.
    # Ease through to the end of the actual dolly on frame 124.
    def after(i):
        u = min(1, (i - 40) / 84)
        t = 18 + 126 * (0.48 * u + 1.04 * u * u - 0.52 * u**3)
        s, x, y = pos(tr, t)
        m = 0.014 * (1 - u * u * (3 - 2 * u)) + 0.003
        return t, np.array((s * (1 + m), x * (1 + m) - 640 * m, y * (1 + m) - 486 * m))

    _, end = after(40)
    v = after(41)[1] - end
    initial = np.array([1.016, -640 * 0.016, -284 * 0.016])

    def frame(i):
        if i < 40:
            n = round(7 * (i / 40) ** 1.5)
            u = i / 40
            target = (
                initial + (end - initial) * u * u * (3 - 2 * u) + (u**3 - u**2) * v * 40
            )
        else:
            t, target = after(i)
            n = round(t) if i <= 124 else 144 + round((i - 124) * 48 / 52)
            if i > 124:
                s, x, y = tr[n]
                target = np.array(
                    [s * 1.003, x * 1.003 - 640 * 0.003, y * 1.003 - 486 * 0.003]
                )
        return resize(raw[n], xf(tr, n, target))

    make(13, frame)


def second_workshop(r, measurements, make):
    tr = camera(measurements)

    def after(i):
        u = min(1, (i - 40) / 84)
        t = 19 + 125 * (0.48 * u + 1.04 * u * u - 0.52 * u**3)
        s, x, y = pos(tr, t)
        m = 0.025 * (1 - u * u * (3 - 2 * u)) + 0.003
        return t, np.array((s * (1 + m), x * (1 + m) - 960 * m, y * (1 + m) - 746 * m))

    _, end = after(40)
    v = after(41)[1] - end
    initial = np.array([1.033, -960 * 0.033, -525 * 0.033])

    def frame(i):
        if i < 40:
            n = round(8 * (i / 40) ** 1.45)
            u = i / 40
            target = (
                initial + (end - initial) * u * u * (3 - 2 * u) + (u**3 - u**2) * v * 40
            )
        elif i <= 124:
            t, target = after(i)
            n = round(t)
        else:
            n = 144 + round((i - 124) * 48 / 52)
            return resize(r[n], (1.003, -960 * 0.003, -746 * 0.003))
        return resize(r[n], xf(tr, n, target))

    make(13, frame)


def track_nose(video):
    """Fit the early window shot from the RGB crop at (784,266), frames 202 onward."""
    source = video[12].astype(float)
    # Position in crop at source frame 214
    x, y = 1044.8 - 784, 389.4 - 266

    yy, xx = np.mgrid[-38:29:2, -17:60:2]
    valid = (xx > 16) | ((xx**2 + yy**2) < 16**2)
    xx, yy = xx[valid], yy[valid]
    src = ndi.gaussian_filter(source[:, :, 1], 1.3)
    ref = ndi.map_coordinates(src, [y + yy, x + xx], order=1)

    def estimate(im, prev):
        frame = ndi.gaussian_filter(im[:, :, 1].astype(float), 1.3)

        def residual(xy):
            a, b, scale, angle = xy
            return (
                ndi.map_coordinates(
                    frame,
                    [b + yy * scale + xx * angle, a + xx * scale - yy * angle],
                    order=1,
                    mode="nearest",
                )
                - ref
            )

        opt = least_squares(residual, prev, loss="soft_l1", f_scale=14, max_nfev=24)
        return opt.x, np.mean(abs(opt.fun))

    params = []
    param = np.array([x, y, 1, 0])
    for im in video:
        param, err = estimate(im, param)

        params.append([*param, err])

    return np.array(params)


def first_window(raw, walk, cam, track, make):
    # Mix in the nonflashing snout from the held wide shot on the tracked face.
    def planar(frame):
        return [
            frame[:720],
            frame[720:900].reshape(360, 640),
            frame[900:].reshape(360, 640),
        ]

    ref = planar(raw[214])

    def nose(arr, n, j):
        x, y, s, a, error = track[n - 202]
        x += 784
        y += 266
        step = 1 if j == 0 else 2
        u, v = round(x / step), round(y / step)
        side = 72 // step
        ys, xs = np.mgrid[v - side : v + side, u - side : u + side]
        X = (xs + 0.5) * step - 0.5 - x
        Y = (ys + 0.5) * step - 0.5 - y
        dx = (X * s + Y * a) / (s * s + a * a)
        dy = (Y * s - X * a) / (s * s + a * a)
        r = np.hypot(dx, dy)
        # Feather along the curtain, avoiding the reflection in the brass eye.
        mask = np.clip((22 - r) / 5, 0, 1)
        mask = np.maximum(
            mask,
            np.clip(1.15 - np.abs(dy + 2) / 9, 0, 1)
            * np.clip((38 + dx) / 12, 0, 1)
            * (dx < 0),
        )
        mask = mask * mask * (3 - 2 * mask)
        dest = arr[v - side : v + side, u - side : u + side]
        patch = ndi.map_coordinates(
            ref[j],
            [(389.4 + dy + 0.5) / step - 0.5, (1044.8 + dx + 0.5) / step - 0.5],
            order=1,
        )
        out = arr.copy()
        out[v - side : v + side, u - side : u + side] = np.rint(
            dest * (1 - mask) + patch * mask
        )
        return out

    def frame(i):
        # The walk is animated on twos. Keep a 12 pose/s cadence after stretching it.
        if i < 165:
            t = round((i // 2) * 74 / 83)
        else:
            t = np.interp(
                i,
                [165, 250, 263, 327, 359, 389, 393],
                [74, 203, 234, 312, 344, 385, 389],
            )
        n = round(t)
        planes = planar(walk[n] if i < 165 else raw[n])
        ds, tx, ty, _ = cam[int(t)]
        z = 1 + (t - n) * ds
        u = np.clip((i - 342) / 48, 0, 1)
        margin = 0.005 + 0.018 * u * u * (3 - 2 * u)
        chunks = []
        for j, ar in enumerate(planes):
            if n >= 229:
                ar = nose(ar, n, j)
            h, w = ar.shape
            left = (margin - tx * (t - n) / 1280) / z
            top = (margin - ty * (t - n) / 720) / z
            span = (1 - 2 * margin) / z
            assert min(left, top, 1 - left - span, 1 - top - span) >= -1e-5, (
                i,
                left,
                top,
                span,
            )
            chunks.append(
                Image.fromarray(ar)
                .resize(
                    (w * 3 // 2, h * 3 // 2),
                    Image.Resampling.LANCZOS,
                    box=(left * w, top * h, (left + span) * w, (top + span) * h),
                )
                .tobytes()
            )
        return b"".join(chunks)

    make(11, frame)

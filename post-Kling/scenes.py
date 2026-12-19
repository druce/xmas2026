"""Original frame maps and composites for the approved Kling retakes."""

import subprocess as sp

import numpy as np
from geometry import camera, planes, pos, resize, track, xf
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from render_animation import ff


def opening(rawRGB, make):
    from edit import TITLE, black

    tr = camera(track("01-camera"))
    scales = gaussian_filter1d(tr[:, 0], 1.4)
    scales[0] = 1
    # Opening: preserve deliberate hand contact. First visible golden seam at 101, full open by 116.
    pace = PchipInterpolator(
        [0, 60, 86, 96, 99, 101, 108, 116, 122, 163, 190, 201, 206],
        [0, 74, 110, 126, 133, 138, 153, 170, 174, 186, 195, 201.5, 206],
    )

    def timing(i):
        if i >= 206:
            return i
        t = float(pace(i))
        return round(t) if i < 117 else t

    # Preserve one smooth push even while the puppet speed changes. End at 90% field width.
    push = CubicHermiteSpline(
        [0, 60, 89, 116, 168, 235, 291, 326],
        [1, 1.0287, 1.0457, 1.0651, 1.0847, 1.101, 1.1099, 1 / 0.90],
        [0.00042, 0.00053, 0.00068, 0.00058, 0.00030, 0.00018, 0.000067, 0],
    )

    def frame(i):
        t = timing(i)
        n = int(t)
        s = scales[n] + (t - n) * (scales[n + 1] - scales[n])
        z = max(1.0, float(push(i)) / s)
        p = Image.fromarray(rawRGB[n])
        if t != n:
            p = Image.blend(p, Image.fromarray(rawRGB[n + 1]), t - n)
        if z > 1.00001:
            p = p.resize(
                (1920, 1080),
                Image.Resampling.LANCZOS,
                (960 - 960 / z, 540 - 540 / z, 960 + 960 / z, 540 + 540 / z),
            )
        t = (i + 0.5) / 24
        f = max(0, min(1, (t - 0.30) / 0.65, (13.1 - t) / 0.7))
        if f:
            matte = TITLE.getchannel("A")
            p.paste(
                TITLE,
                (0, 1080 - TITLE.height),
                matte if f >= 1 else matte.point(lambda a: round(a * f)),
            )
        if t < 0.8:
            p = Image.blend(black, p, t / 0.8)
        return p.tobytes()

    assert all(timing(i) == i for i in range(206, 327))
    make(0, frame)


def payroll(r, make):
    tr = camera(track("06-camera"))
    tr[179:] = tr[179].copy()
    # Track the robot's resting hands with the brass fittings and laptop.
    offsets = track("06-hands").reshape(180, 7, 2)
    drift = gaussian_filter1d(np.median(offsets, axis=1), 2.1, axis=0)
    drift[:58] = 0
    mask = Image.new("L", (1920, 1080), 0)
    ImageDraw.Draw(mask).polygon(
        [
            (758, 762),
            (850, 735),
            (927, 677),
            (952, 664),
            (980, 646),
            (1005, 610),
            (1040, 575),
            (1170, 574),
            (1248, 603),
            (1248, 800),
            (980, 824),
            (789, 865),
            (758, 850),
        ],
        fill=255,
    )
    mask = mask.filter(ImageFilter.GaussianBlur(8))
    plate = [Image.fromarray(a) for a in planes(r[0])]

    def rest(video, s, x, y):
        for j, a in enumerate(planes(video)):
            k = 2 if j else 1
            left, t = int((720 * s + x) / k), int((532 * s + y) / k)
            rt, bt = int((1286 * s + x) / k), int((892 * s + y) / k)
            box = (
                (left * k - x) / s,
                (t * k - y) / s,
                (rt * k - x) / s,
                (bt * k - y) / s,
            )
            size = (rt - left, bt - t)
            alpha = mask.resize(size, Image.Resampling.BILINEAR, box)
            still = plate[j].resize(
                size, Image.Resampling.LANCZOS, tuple(b / k for b in box)
            )
            a[t:bt, left:rt] = np.asarray(
                Image.composite(still, Image.fromarray(a[t:bt, left:rt]), alpha)
            )

    # Interpolate the small movements in the close-up. Keep the spinners at normal speed.
    def close(i):
        t = 57 * i / 166
        n = int(t)
        out = np.array(
            Image.blend(Image.fromarray(r[n]), Image.fromarray(r[n + 1]), t - n)
        )
        m = i if i < 55 else i - 55 if i < 110 else min(57, i - 109)
        for j, (a, b) in enumerate(zip(planes(out), planes(r[m]))):
            k = 2 if j else 1
            sl = np.s_[526 // k : 694 // k, 656 // k : 946 // k]
            a[sl] = b[sl]
        rest(out, 1, 0, 0)
        return out.tobytes()

    # Retain the new exchanged glance as the elf comes into view.
    path = PchipInterpolator(
        [166, 194, 214, 229, 246, 269], [57, 85, 104, 125, 152, 179]
    )
    play = PchipInterpolator(
        [166, 214, 222, 229, 234, 239, 241, 249, 256, 264, 270],
        [57, 105, 115, 129, 150, 191, 204, 220, 245, 261, 276],
    )
    # Choose one clean exposure per stop-motion pose on the downbeat.
    bow = [280, 282, 284, 286, 288, 290, 292, 296, 300, 302, 306]

    def times(i):
        if i <= 270:
            n = round(float(play(i)))
        elif i <= 281:
            n = bow[i - 271]
        else:
            n = 306 + round((i - 281) * 30 / 55)
        t = float(path(min(i, 269)))
        return max(n, int(np.ceil(t - 1e-7))), t

    # Keep the boxes still while the heads move above them. All source frames
    # involved here have an identical locked-off camera position.
    def hold(n, i):
        if n < 198:
            return r[n]
        out = r[n].copy()
        deer = [
            264,
            266,
            268,
            270,
            274,
            276,
            278,
            280,
            282,
            284,
            286,
            288,
            290,
            292,
            294,
            296,
            298,
            300,
            302,
            304,
            306,
        ]
        m = deer[i - 261] if 261 <= i <= 281 else n
        for j, (a, b, c) in enumerate(zip(planes(out), planes(r[190]), planes(r[m]))):
            k = 2 if j else 1
            yy, xx = np.ogrid[322 // k : 1080 // k, 0 : 948 // k]
            x, y = xx * k, yy * k
            edge = np.interp(
                x,
                [0, 280, 376, 480, 564, 648, 682, 725, 771, 804, 866, 946],
                [402, 411, 411, 383, 341, 355, 430, 448, 389, 384, 379, 390],
            )
            alpha = np.minimum(
                np.clip((y - edge) / 30, 0, 1), np.clip((923 - x) / 24, 0, 1)
            )
            alpha = alpha * (3 - 2 * alpha) * alpha
            sl = np.s_[322 // k : 1080 // k, 0 : 948 // k]
            a[sl] = np.rint(b[sl] * alpha + a[sl] * (1 - alpha))
            if m != n:
                yy, xx = np.ogrid[470 // k : 944 // k, 874 // k : 1194 // k]
                x, y = xx * k, yy * k
                alpha = np.minimum(
                    np.clip((160 - abs(x - 1034)) / 24, 0, 1),
                    np.clip((237 - abs(y - 707)) / 36, 0, 1),
                )
                alpha = alpha * (3 - 2 * alpha) * alpha
                sl = np.s_[470 // k : 944 // k, 874 // k : 1194 // k]
                a[sl] = np.rint(c[sl] * alpha + a[sl] * (1 - alpha))
        return out

    def frame(i):
        if i <= 166:
            return close(i)
        n, t = times(i)
        take = hold(n, i)
        s, x, y = tr[n]
        z = max(1.0, pos(tr, t)[0] / s)
        dx, dy = (1 - z) * 1920, (1 - z) * 430
        if z > 1.00001:
            out = (
                np.frombuffer(resize(take, (z, dx, dy)), "uint8")
                .reshape((1620, 1920))
                .copy()
            )
        else:
            out = take.copy()
        ax, ay = drift[min(n, 179)]
        rest(out, s * z, (x + ax * s) * z + dx, (y + ay * s) * z + dy)
        return out.tobytes()

    make(5, frame)


def jump(r, make):
    speed = PchipInterpolator(
        [0, 26, 30, 34, 38, 42, 58, 79], [0, 73, 85, 99, 114, 128, 158, 192]
    )
    indices = np.rint(speed(np.arange(80))).astype(int)
    make(10, lambda i: resize(r[indices[i]]))


def mask(r, make):
    # Use the captured poses, including the blink and recoil.
    idx = [
        0,
        2,
        4,
        6,
        8,
        10,
        12,
        14,
        16,
        18,
        20,
        21,
        *range(22, 36),
        36,
        37,
        38,
        39,
        39,
        40,
        41,
        41,
        42,
        43,
        43,
        44,
        45,
        45,
        46,
        47,
        48,
        49,
        50,
        51,
        52,
        53,
    ]
    assert len(idx) == 48

    def frame(i):
        if i < len(idx):
            return r[idx[i]].tobytes()
        # Cut wider on the release. Ease out of a slight crop into the final wide.
        u = min(1, (i - len(idx)) / (75 - len(idx)))
        m = 0.070 * (1 - u) ** 2 * (1 + 1.5 * u)
        n = 69 + round((i - 48) * 27 / 32)
        if m < 0.0001:
            return r[n].tobytes()
        return resize(r[n], (1 + m, -1200 * m, -735 * m))

    make(12, frame)


def window(r, make, plate):
    tr = camera(track("09.1-camera"))
    walk = np.memmap(plate, "uint8", "r").reshape((-1, 1620, 1920))
    speed = PchipInterpolator(
        [165, 207, 250, 266, 303, 310, 319, 327, 367, 386, 393],
        [54, 106, 165, 204, 272, 279, 288, 296, 353, 374, 381],
    )

    def frame(i):
        if i < 165:
            x = walk[min(81, round(i * 81 / 165))]
            s, dx, dy = 1.0, 0.0, 0.0
        else:
            t = float(speed(i))
            n = round(t)
            x = r[n]
            if i >= 386:
                return x.tobytes()
            s, dx, dy = xf(tr, n, pos(tr, t))
        u = min(1, max(0, (i - 343) / 43))
        m = 0.012 * (1 - u * u * (3 - 2 * u))
        return resize(x, (s * (1 + m), dx * (1 + m) - 960 * m, dy * (1 + m) - 540 * m))

    make(11, frame)


def workshop(r, make, card_path):
    P = np.zeros((193, 3))
    P[:177] = track("09.3-fit")
    P[177:] = [1, 0, 0]
    for k in range(177, 185):
        P[k] = P[188] + (P[176] - P[188]) * ((185 - k) / 9) ** 2
    smooth = gaussian_filter1d(P, 1.6, axis=0)
    start = 60
    last = 124
    path = CubicHermiteSpline(
        [start, last],
        [smooth[start], [1, 0, 0]],
        [(smooth[start + 2] - smooth[start - 2]) / 4, [0, 0, 0]],
    )

    def index(i):
        if 40 <= i < 60:
            return 56 + round((i - 40) * 4 / 20)
        return i

    def target(i):
        if i < start:
            return smooth[i]
        if i >= last:
            return P[188]
        return path(i)

    # The center keeps the source time. Use the stationary border of the wide
    # from the same shot where the faster pullback reaches the set edges first.
    def render(i):
        n = index(i)
        if i < 40 or i >= 185:
            return r[n].tobytes()
        goal = target(i)
        s, x, y = xf(P, n, goal)
        if (
            s >= 1
            and x <= 0
            and y <= 0
            and x + s * 1920 >= 1920
            and y + s * 1080 >= 1080
        ):
            return resize(r[n], (s, x, y))
        if i < last:
            wide = np.frombuffer(resize(r[188], goal), "uint8").reshape(1620, 1920)
        else:
            wide = r[188]
        chunks = []
        for j, (a, b) in enumerate(zip(planes(r[n]), planes(wide))):
            k = 2 if j else 1
            h, w = a.shape
            X = x / k
            Y = y / k
            left = max(0, int(np.ceil(X)))
            t = max(0, int(np.ceil(Y)))
            right = min(w, int(np.floor(X + w * s)))
            bottom = min(h, int(np.floor(Y + h * s)))
            box = (
                max(0, (left - X) / s),
                max(0, (t - Y) / s),
                min(w, (right - X) / s),
                min(h, (bottom - Y) / s),
            )
            patch = Image.fromarray(a).resize(
                (right - left, bottom - t), Image.Resampling.LANCZOS, box
            )
            xx = np.minimum(np.arange(right - left), np.arange(right - left)[::-1])
            yy = np.minimum(np.arange(bottom - t), np.arange(bottom - t)[::-1])
            weight = np.clip(
                np.minimum(yy[:, None], xx[None, :]) * k / 26, 0, 1
            ).astype("f")
            alpha = Image.fromarray(
                np.rint(255 * weight * weight * (3 - 2 * weight)).astype("uint8")
            )
            result = Image.fromarray(b)
            result.paste(patch, (left, t), alpha)
            chunks.append(result.tobytes())
        return b"".join(chunks)

    def dissolve():
        card = sp.check_output(
            ff(
                "-i",
                card_path,
                "-ss",
                2,
                "-frames:v",
                1,
                "-pix_fmt",
                "yuv420p",
                "-f",
                "rawvideo",
                "-",
            )
        )
        b = Image.frombytes("L", (1920, 1620), card)

        def frame(i):
            u = min(1, max(0, ((3689 + i + 0.5) / 24 - 153.7) / 0.88))
            if u >= 1:
                return card
            a = Image.frombytes("L", (1920, 1620), render(min(192, 177 + i)))
            return Image.blend(a, b, u * u * (3 - 2 * u)).tobytes()

        make(14, frame)

    assert all(index(i) == i for i in range(60, 193))
    make(13, render)
    dissolve()

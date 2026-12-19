"""Run from project root with numpy, Pillow and ffmpeg."""

from PIL import Image, ImageDraw, ImageFilter
from pathlib import Path
import numpy as np, subprocess, math, wave

folder = Path("References/008-02-unplugged")
S = 3
size = (650 * S, 366 * S)


def read(p):
    return Image.open(p).convert("RGB").resize(size, Image.Resampling.LANCZOS)


ready, strain, end = map(
    read, [folder / "ready.png", folder / "strain.png", folder.with_suffix(".png")]
)


def mask(coords, blur=3):
    m = Image.new("L", size)
    ImageDraw.Draw(m).polygon([(x * S, y * S) for x, y in coords], 255)
    return m.filter(ImageFilter.GaussianBlur(blur * S))


# Register the clenched expression once, with the feather inside the fur.
# The ready plate supplies the silhouette, grip, skates, cable and entire set.
face = mask(
    [
        (273, 184),
        (290, 171),
        (334, 171),
        (354, 181),
        (353, 205),
        (345, 217),
        (334, 228),
        (322, 238),
        (310, 238),
        (289, 228),
        (278, 217),
    ],
    blur=2,
)
braced = ready.copy()
braced.paste(strain, (-5 * S, 0), face)
adult = mask(
    [(8, 61), (194, 52), (202, 160), (168, 206), (142, 270), (70, 267), (8, 218)], 2
)
plant = mask(
    [
        (200, 0),
        (650, 0),
        (650, 270),
        (462, 280),
        (369, 200),
        (355, 170),
        (342, 163),
        (333, 118),
        (310, 115),
        (245, 130),
        (222, 173),
        (201, 170),
    ],
    2,
)
rng = np.random.default_rng(111)
stars = [
    (rng.integers(216, 602), rng.integers(3, 29), rng.uniform(0, 6), rng.uniform(3, 7))
    for _ in range(65)
]
stars += [
    (x, y, i, 5)
    for i, (x, y) in enumerate(
        [
            (243, 32),
            (311, 15),
            (408, 29),
            (464, 13),
            (203, 47),
            (578, 20),
            (77, 19),
            (370, 8),
        ]
    )
]
Y, X = np.mgrid[-26:27, -26:27]
r = X * X + Y * Y
flare = (
    np.exp(-r / 14)
    + 0.24 * np.exp(-r / 180)
    + 0.65 * np.exp(-X * X / 2 - Y * Y / 125)
    + 0.5 * np.exp(-Y * Y / 2 - X * X / 95)
)[:, :, None] * [162, 206, 255]


def sparkle(a, x, y, k):
    x, y = int(x * S), int(y * S)
    if min(x, y) < 27 or x >= size[0] - 27:
        return
    patch = a[y - 26 : y + 27, x - 26 : x + 27]
    patch[:] = np.minimum(255, patch + flare * k)


def frame(i):
    t = i / 24
    if i < 30:
        pic = ready if i < 12 else braced
    else:
        pic = end.copy()
        if i < 45:
            m = plant.copy()
            d = ImageDraw.Draw(m)
            for x, x2, off in [
                (0, 360, 32),
                (360, 455, 34),
                (455, 575, 39),
                (575, 650, 36),
            ]:
                if i >= off and i != off + 2:
                    d.rectangle((x * S, 0, x2 * S, size[1]), fill=0)
            if i < 42:
                pic.paste(ready, (0, 0), m.filter(ImageFilter.GaussianBlur(6)))
        if i < 54:
            pic.paste(ready, (0, 0), adult)
    a = np.array(pic).copy()
    for j, (x, y, p, w) in enumerate(stars):
        if 479 < x < 575:
            continue
        sparkle(
            a,
            x,
            y,
            (0.17 + 0.83 * (0.5 + 0.5 * math.sin(t * w + p)) ** 4)
            * (0.37 if j < 65 else 1.5),
        )
    dt = t - 1.25
    if 0 <= dt < 0.42:
        for j in range(15):
            v = 78 + j * 7
            sparkle(
                a,
                358 + dt * v * math.cos(j * 4),
                303 - dt * v * abs(math.sin(j * 4)) + 236 * dt**2,
                1.7 * (1 - dt / 0.42),
            )
        if i < 33:
            y, x = np.mgrid[-150:150, -150:150]
            b = a[759:1059, 924:1224]
            b[:] = np.minimum(
                255,
                b
                + np.exp(-(x * x + y * y) / 5600)[:, :, None]
                * [175, 214, 255]
                * (33 - i)
                / 3,
            )
    z = 0.042 * (1 - math.cos(math.pi * i / 83)) / 2
    return Image.fromarray(a).resize(
        (1920, 1080),
        Image.Resampling.BICUBIC,
        box=(
            size[0] * z * 0.46,
            size[1] * z * 0.39,
            size[0] * (1 - z * 0.54),
            size[1] * (1 - z * 0.61),
        ),
    )


sr = 48000
t = np.arange(sr * 7 // 2) / sr - 1.25
u = t.clip(0)
fx = (t >= 0) * (
    0.16 * np.sin(6.283 * (625 * u - 2900 * u * u)) * np.exp(-36 * u)
    + 0.07 * rng.normal(size=len(t)) * np.exp(-65 * u)
    + 0.035 * np.sin(6.283 * 225 * (1 - np.exp(-3 * u))) * np.exp(-4 * u)
)


def write_effect():
    with wave.open(str(folder / "pop.wav"), "wb") as f:
        f.setparams((1, 2, sr, 0, "NONE", "NONE"))
        f.writeframes((fx * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    write_effect()
    subprocess.run(
        [__import__("sys").executable, "render_animation.py", folder.name], check=True
    )

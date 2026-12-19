"""Opening miniature set. Coordinates use the lower 610 rows of the 1672px reference."""

from functools import lru_cache
from math import sin, pi, sqrt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops

Y = 331


def envelope(t, start, up, hold, down):
    f = max(0, min(1, (t - start) / up, (start + up + hold + down - t) / down))
    return f * f * (3 - 2 * f)


def layer(source, outline, feather=1):
    x, y = np.array(outline).min(axis=0)
    right, bottom = np.array(outline).max(axis=0)
    p = int(3 * feather + 1)
    rect = (int(x - p), int(y + Y - p), int(right + p), int(bottom + Y + p))
    tile = source.crop(rect).convert("RGBA")
    alpha = Image.new("L", tile.size)
    ImageDraw.Draw(alpha).polygon(
        [(a - rect[0], b + Y - rect[1]) for a, b in outline], fill=255
    )
    tile.putalpha(alpha.filter(ImageFilter.GaussianBlur(feather)))
    return tile, rect[:2]


@lru_cache(1)
def display():
    # Precompose the legible, static ChatGPT home screen in the laptop's perspective.
    screen = Image.new("RGB", (540, 340), "#202124")
    d = ImageDraw.Draw(screen)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 58)
    for y in (28, 40):
        d.rounded_rectangle((20, y, 48, y + 4), radius=2, fill="#dadce1")
    d.ellipse((475, 17, 514, 56), fill="#149478")
    d.text((270, 143), "ChatGPT", font=font, anchor="mm", fill="white")
    d.rounded_rectangle(
        (43, 204, 497, 275), radius=36, fill="#393a3d", outline="#5e6267", width=2
    )
    d.text(
        (70, 239),
        "+   Ask anything",
        anchor="lm",
        font=font.font_variant(size=25),
        fill="#dddfe4",
    )
    d.ellipse((435, 216, 482, 263), fill="white")
    d.line([(445, 240), (458, 227), (471, 240)], fill="black", width=4)
    d.line([(458, 228), (458, 252)], fill="black", width=4)
    pts = [(1097, 306), (1231, 314), (1217, 403), (1085, 392)]
    x0, y0 = 1084, 305
    rows = []
    dest = []
    for (x, y), (a, b) in zip(pts, [(0, 0), (540, 0), (540, 340), (0, 340)]):
        x = (x - x0) * 3
        y = (y - y0) * 3
        rows.extend(
            [[x, y, 1, 0, 0, 0, -x * a, -y * a], [0, 0, 0, x, y, 1, -x * b, -y * b]]
        )
        dest.extend([a, b])
    coeff = np.linalg.solve(rows, dest)
    return screen.convert("RGBA").transform(
        (450, 306), Image.Transform.PERSPECTIVE, coeff, Image.Resampling.BICUBIC
    ).resize((150, 102), Image.Resampling.LANCZOS), (x0, y0 + Y)


# Contact times are in seconds. A short return after contact gives each wrist
# just a little bounce before the mallet settles back on the work.
TAPS = (
    (249, 468, 17, 2, 0.80, (1.48, 2.08, 6.72, 10.04, 10.77)),
    (491, 561, -26, -24, 1.00, (3.14, 3.89, 8.03, 8.62, 12.42)),
    (1108, 558, -22, -2, 0.95, (2.65, 5.53, 6.09, 9.37, 11.68, 13.06)),
)


@lru_cache(128)
def mallet(dx, dy, size, step):
    # The grip pivots at the wrist. Project the wood and brass bands into
    # the mallet's rotating local axes, with the head normal to the handle.
    scale = 4
    y, x = np.mgrid[-45 * scale : 45 * scale, -45 * scale : 45 * scale] / scale
    theta = np.arctan2(dy, dx) - np.sign(dx) * step * 0.043
    along = x * np.cos(theta) + y * np.sin(theta)
    cross = (y * np.cos(theta) - x * np.sin(theta)) * np.sign(dx)
    length = np.hypot(dx, dy)
    face = (along - length) / size
    v = cross / size
    canvas = np.zeros((*x.shape, 4), dtype="uint8")

    def wood(region, normal, tint, grain=0):
        light = (
            0.49 + 0.51 * np.sqrt(np.maximum(0, 1 - normal**2)) - 0.28 * normal + grain
        )
        canvas[region, :3] = np.clip(light[region, None] * np.array(tint), 0, 255)
        canvas[region, 3] = 255

    wood((along >= 2) & (along < length) & (abs(v) < 2.15), v / 2.15, (201, 114, 46))
    head = (abs(face) < 5.7) & (abs(v) < 9.2) & (abs(v) + abs(face) < 14.2)
    wood(
        head,
        face * np.sign(dx) / 5.7,
        (186, 93, 33),
        0.058 * np.sin(6 * face + v * 0.35),
    )
    wood(head & (abs(v) > 6.1), face * np.sign(dx) / 5.7, (255, 190, 76))
    wood(head & (abs(v) < 0.72), face * np.sign(dx) / 5.7, (125, 54, 21))
    wood(head & (v < -7.85), face * np.sign(dx) / 5.7, (255, 223, 149))
    # The handle passes behind the curled fingers.
    canvas[along < 5 * size, 3] = 0
    return Image.fromarray(canvas).resize((90, 90), Image.Resampling.LANCZOS)


def tap_tools(im, t, grips):
    for j, (x, y, dx, dy, size, times) in enumerate(TAPS):
        rise = 0.0
        for i, contact in enumerate(times):
            dt = t - contact
            strength = (1, 0.73, 0.87, 0.68, 0.96, 0.73)[(i + j) % 6]
            rise = max(
                rise,
                strength * envelope(dt, -0.43, 0.27, 0.025, 0.135),
                0.16 * envelope(dt, 0, 0.07, 0.01, 0.13),
            )
        step = round(11 * rise)
        sprite = mallet(dx, dy, size, step)
        im.paste(sprite, (x - 45, y - 45 - round(2 * rise)), sprite)
        if step:
            palm, (left, top) = grips[j]
            im.paste(palm, (left, top - round(2.6 * rise)), palm)


class Workshop:
    def __init__(self, base, poses):
        self.base = base
        self.grips = [
            layer(
                base,
                [
                    (x - 12, y - Y - 6),
                    (x + 8, y - Y - 7),
                    (x + 10, y - Y + 4),
                    (x - 10, y - Y + 6),
                ],
                1.4,
            )
            for x, y, *_ in TAPS
        ]
        self.shut = layer(
            poses["work"],
            [
                (373, 278),
                (403, 267),
                (598, 272),
                (626, 342),
                (617, 490),
                (395, 517),
                (305, 490),
                (257, 435),
                (279, 396),
                (296, 377),
                (262, 345),
                (263, 312),
                (328, 280),
                (353, 281),
            ],
            4,
        )
        self.opened = layer(
            poses["open"],
            [
                (312, 357),
                (345, 303),
                (366, 278),
                (558, 225),
                (616, 291),
                (625, 369),
                (602, 404),
                (439, 403),
                (378, 386),
                (308, 404),
                (283, 385),
            ],
            3,
        )
        self.blink = layer(
            poses["open"],
            [
                (1299, 331),
                (1306, 316),
                (1337, 311),
                (1338, 355),
                (1321, 373),
                (1294, 363),
            ],
            2,
        )
        self.flakes = np.random.default_rng(1225).random((55, 5))
        self.rocker = layer(
            base,
            [
                (1126, 231),
                (1133, 223),
                (1143, 228),
                (1151, 209),
                (1143, 203),
                (1135, 198),
                (1149, 173),
                (1165, 179),
                (1174, 198),
                (1206, 202),
                (1203, 222),
                (1213, 230),
                (1192, 244),
                (1151, 246),
            ],
            0.8,
        )
        self.train = layer(
            base,
            [
                (391, 218),
                (405, 215),
                (405, 183),
                (421, 183),
                (421, 201),
                (434, 201),
                (434, 191),
                (443, 191),
                (443, 202),
                (472, 197),
                (481, 245),
                (390, 247),
            ],
            0.8,
        )
        self.car = layer(
            base,
            [
                (615, 222),
                (641, 221),
                (648, 212),
                (668, 212),
                (676, 223),
                (684, 224),
                (687, 242),
                (616, 246),
            ],
            0.65,
        )
        self.hands = [
            (
                [
                    (336, 214),
                    (359, 202),
                    (382, 205),
                    (386, 223),
                    (357, 231),
                    (339, 232),
                ],
                1.16,
                4,
                -4,
            ),
            (
                [(1037, 204), (1062, 202), (1085, 222), (1075, 230), (1047, 226)],
                3.32,
                5,
                -4,
            ),
            ([(608, 208), (622, 202), (641, 207), (633, 220), (611, 227)], 6.26, 5, -3),
            (
                [(1210, 220), (1230, 211), (1248, 222), (1245, 234), (1216, 236)],
                9.13,
                -3,
                -4,
            ),
            (
                [(1010, 131), (1030, 122), (1049, 134), (1047, 146), (1012, 145)],
                11.26,
                4,
                -3,
            ),
        ]
        self.hands = [
            (layer(base, pts, 2), when, x, y) for pts, when, x, y in self.hands
        ]

    def draw(self, im, t, u):
        def put(pair, dx=0, dy=0, angle=0):
            sprite, (x, y) = pair
            if angle:
                sprite = sprite.rotate(angle, Image.Resampling.BICUBIC)
            im.paste(sprite, (x + round(dx), y + round(dy)), sprite)

        put(display())
        for hand, when, x, y in self.hands:
            f = envelope(u, when, 0.37, 0.22, 0.48)
            if f:
                put(hand, x * f, y * f)
        # Independently timed toy gestures, with rests between beats.
        train = envelope(u, 1.42, 0.55, 0.65, 0.54) + envelope(
            u, 10.43, 0.34, 0.08, 0.47
        )
        if train:
            put(self.train, 4 * train)
        car = envelope(u, 6.48, 0.62, 0.66, 0.54)
        if car:
            put(self.car, 5 * car)
        for when in (3.7, 11.92):
            dt = u - when
            if 0 < dt < 1.86:
                angle = 5.2 * sin(dt * 6.4) * np.exp(-dt * 1.05)
                put(self.rocker, angle=angle)
        tap_tools(im, round(t * 12) / 12, self.grips)
        if t < 4.2:
            put(self.shut)
        elif t >= 4.85:
            put(self.opened)
        for start in (2.42, 5.24, 8.91, 12.78):
            if start <= t < start + 0.15:
                put(self.blink)
        # Snow is confined to the curved glass. Fine flakes fall behind the house.
        snow = Image.new("RGBA", (416, 416))
        d = ImageDraw.Draw(snow)
        for a, b, c, k, h in self.flakes:
            x = 52 + 43 * (a * 2 - 1) + 2.5 * sin(t * 1.9 + h * 6)
            span = sqrt(46**2 - (x - 52) ** 2)
            y = 52 - span + ((b * span * 2 + (12 + 23 * c) * t) % (2 * span))
            if y > 89 or (k < 0.68 and 32 < x < 73 and y > 46):
                continue
            r = 0.52 + 1.14 * k**2
            alpha = int(
                min(1, (y - 52 + span) / 5, (52 + span - y) / 4) * (148 + 103 * k)
            )
            d.ellipse(
                (4 * (x - r), 4 * (y - r), 4 * (x + r), 4 * (y + r)),
                fill=(244, 250, 255, alpha),
            )
        snow = snow.resize((104, 104), Image.Resampling.LANCZOS)
        im.paste(snow, (81, 291 + Y), snow)

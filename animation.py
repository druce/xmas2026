"""Replacement puppet poses, miniature lighting, particle effects and camera."""

from bisect import bisect_right
from functools import lru_cache
from math import asin, atan2, sin, cos, pi, exp
from PIL import Image, ImageDraw, ImageFilter, ImageChops
import numpy as np
import edit, bear_scene
from camera_plan import shots, END_CARD_IN, END_CARD_FULL

W, H = 1920, 1080
B = Image.Resampling.BICUBIC
L = Image.Resampling.LANCZOS
ease = edit.ease


def pulse(t, c, w=0.2):
    return exp(-(((t - c) / w) ** 2))


def wave(t, hz=1):
    return 0.5 + 0.5 * sin(2 * pi * t * hz)


@lru_cache(512)
def mask(w, h, r):
    a = Image.new("L", (w, h), 0)
    ImageDraw.Draw(a).rectangle((r, r, w - r - 1, h - r - 1), fill=255)
    return a.filter(ImageFilter.GaussianBlur(r * 0.5))


@lru_cache(512)
def lamp(r, rgb, star):
    y, x = np.mgrid[-r : r + 1, -r : r + 1] / r
    d = x * x + y * y
    f = 0.46 * np.exp(-5 * d) + 0.8 * np.exp(-42 * d)
    if star:
        f += 1.1 * np.exp(-d * 4) * (np.exp(-x * x * 520) + np.exp(-y * y * 520))
    return Image.fromarray(np.clip(f[:, :, None] * rgb, 0, 255).astype("uint8"))


gold = (255, 172, 66)
blue = (156, 206, 255)
red = (255, 40, 18)

# 07.2: bass and percussion attacks in audio-final.m4a, in master seconds.
# Snap each kick and its halfway reset separately to avoid accumulating drift.
KICK_BEATS = (
    111.026, 111.460, 111.892, 112.328, 112.760, 113.208,
    113.632, 114.072, 114.500, 114.936, 115.372,
)
KICK_FRAMES = tuple(round(t * 24) for t in KICK_BEATS)
RESET_FRAMES = tuple(round((a + b) * 12) for a, b in zip(KICK_BEATS, KICK_BEATS[1:]))


def scale_box(box, s):
    return tuple(round(a * s) for a in box)


class Stage:
    def __init__(self, i):
        self.i = i + 1
        self.key, self.keys = shots[i]
        self.folder = edit.ART / self.key
        self.base = edit.get_art(self.key)
        self.s = self.base.width / 800
        self.poses = {}
        for name in {
            1: ["work", "open"],
            2: ["lower", "reach"],
            3: ["type"],
            4: ["teach"],
            5: ["down"],
            6: ["step"],
            7: ["step"],
            8: ["down"],
            9: ["stride", "background"],
            11: ["background"],
            12: ["lift", "background"],
            13: ["alarm"],
            14: ["bow"],
        }.get(i + 1, []):
            self.poses[name] = (
                Image.open(self.folder / (name + ".png"))
                .convert("RGB")
                .resize(self.base.size, L)
            )
        self.rng = np.random.default_rng(1224)
        self.snow = self.rng.random((235, 4))
        self.stars = self.rng.random((74, 4))
        if self.i == 1:
            from workshop import Workshop

            self.workshop = Workshop(self.base, self.poses)
        if self.i == 4:
            self.prepare_pupils()
        if self.i == 6:
            self.prepare_exit()
        if self.i == 8:
            self.prepare_kick_line()
        if self.i == 9:
            self.prepare_glide()
        if self.i == 11:
            self.prepare_dark_rink()
        if self.i == 14:
            self.prepare_finale()
        if self.i == 15:
            self.previous = Stage(13).picture(END_CARD_IN)

    def prepare_pupils(self):
        # Pivot the three red mittens at the shoulder joints. Keep the box
        # lining behind the arms and the rest of each puppet in register.
        self.arms_down = self.base.copy()
        for x in (369, 445, 522):
            pivot = scale_box((x + 8, 323), self.s)
            outline = [
                (x - 7, 305),
                (x - 4, 299),
                (x + 3, 299),
                (x + 7, 303),
                (x + 7, 310),
                (x + 11, 322),
                (x + 6, 325),
                (x + 1, 316),
                (x - 5, 313),
            ]
            arm, (x0, y0, _, _) = self.silhouette(self.base, outline)
            # Borrow bare cardboard between the teacher and the first pupil.
            rect = scale_box((x - 12, 284, x + 14, 324), self.s)
            donor = self.base.crop(scale_box((344, 306, 355, 343), self.s))
            m = Image.new("L", self.base.size)
            pts = [
                (x - 9, 286),
                (x + 13, 286),
                (x + 13, 297),
                (x + 8, 304),
                (x + 8, 315),
                (x + 11, 322),
                (x, 322),
                (x - 9, 315),
            ]
            ImageDraw.Draw(m).polygon([scale_box(p, self.s) for p in pts], fill=255)
            matte = m.filter(ImageFilter.GaussianBlur(1.1 * self.s)).crop(rect)
            self.arms_down.paste(donor.resize(matte.size, B), rect[:2], matte)
            r = round(32 * self.s)
            local = Image.new("RGBA", (2 * r, 2 * r))
            local.paste(arm, (x0 - pivot[0] + r, y0 - pivot[1] + r))
            down = local.rotate(132, B)
            self.arms_down.paste(down, (pivot[0] - r, pivot[1] - r), down)

    def prepare_exit(self):
        # Use the original bodies and props for both poses. Align the lowered
        # heads to the collars, keeping the tools, books and box rims in front.
        step = self.poses["step"]
        before = self.base.copy()
        after = self.base.copy()

        def patch(dst, points, dy=0):
            layer, bounds = self.silhouette(step, points)
            dst.paste(layer, (bounds[0], bounds[1] + round(dy * self.s)), layer)

        patch(
            before,
            [
                (372, 237),
                (454, 235),
                (464, 320),
                (426, 330),
                (412, 354),
                (389, 366),
                (382, 355),
                (373, 357),
                (370, 342),
                (373, 304),
                (364, 275),
            ],
        )
        patch(
            after,
            [
                (8, 120),
                (52, 80),
                (79, 70),
                (91, 45),
                (208, 45),
                (211, 121),
                (180, 172),
                (155, 186),
                (141, 211),
                (104, 213),
                (85, 193),
                (52, 199),
                (15, 193),
            ],
            -24,
        )
        patch(
            after,
            [
                (174, 27),
                (359, 27),
                (365, 139),
                (337, 142),
                (329, 175),
                (304, 195),
                (259, 194),
                (240, 168),
                (206, 168),
                (174, 167),
            ],
            -19,
        )
        self.exit_poses = before, after

    def prepare_finale(self):
        # Keep the foreground trio and tree in the same exposure on the cut.
        self.bowed = self.base.copy()
        for points in [
            [
                (61, 209),
                (102, 201),
                (103, 170),
                (153, 166),
                (153, 148),
                (352, 148),
                (355, 191),
                (333, 196),
                (330, 258),
                (198, 254),
                (190, 251),
                (151, 250),
                (122, 257),
                (57, 256),
            ],
            [
                (445, 149),
                (644, 149),
                (646, 169),
                (714, 170),
                (717, 205),
                (762, 209),
                (764, 255),
                (487, 256),
                (481, 211),
                (456, 193),
                (444, 193),
            ],
        ]:
            layer, bounds = self.silhouette(self.poses["bow"], points)
            self.bowed.paste(layer, bounds[:2], layer)

    def prepare_kick_line(self):
        # The two painted poses put the elf's raised shoe in front of the
        # reindeer's back leg. Trace that overlap so only the dancers reset.
        def pose_mask(points):
            m = Image.new("L", self.base.size)
            ImageDraw.Draw(m).polygon(
                [scale_box(p, self.base.width / 1672) for p in points], fill=255
            )
            return m.filter(ImageFilter.GaussianBlur(1.3))

        self.deer_down = pose_mask([
            (581, 507), (682, 507), (713, 514), (765, 510), (773, 658),
            (773, 799), (582, 799), (582, 740), (607, 724), (617, 709),
            (617, 705), (624, 701), (646, 680), (646, 660), (635, 647),
            (619, 641), (603, 645), (584, 666), (579, 666), (576, 611),
        ])
        self.robots_down = pose_mask([
            (796, 263), (1600, 263), (1600, 799), (780, 799),
            (780, 526), (795, 498),
        ])
        self.watching = self.poses["down"].copy()
        self.watching.paste(self.base, (0, 0), self.robots_down)

    def kick_line(self, im, t):
        # picture() samples frame centers. Use the frame's presentation time
        # here instead of the rounded stop-motion clock used by other shots.
        frame = int(t * 24)
        kicks = bisect_right(KICK_FRAMES, frame)
        extended = kicks > bisect_right(RESET_FRAMES, frame)
        if frame < KICK_FRAMES[0] + 5:
            im.paste(self.watching if extended else self.poses["down"])
            return
        if kicks < 2 or not extended:
            im.paste(self.poses["down"], (0, 0), self.deer_down)
        if not extended:
            im.paste(self.poses["down"], (0, 0), self.robots_down)

    def replace(self, im, name, box, r=6, dx=0, dy=0, angle=0):
        rect = scale_box(box, self.s)
        a = (self.poses[name] if name else self.base).crop(rect)
        w, h = a.size
        if angle:
            a = a.rotate(angle, B)
        im.paste(
            a,
            (rect[0] + round(dx * self.s), rect[1] + round(dy * self.s)),
            mask(w, h, round(r * self.s)),
        )

    def glow(self, im, x, y, r, k=1, col=gold, star=False):
        if k < 0.035:
            return
        r = max(2, round(r * self.s))
        x, y = round(x * self.s) - r, round(y * self.s) - r
        g = lamp(r, col, star)
        if k != 1:
            g = g.point(lambda p: p * k)
        im.paste(
            ImageChops.add(im.crop((x, y, x + 2 * r + 1, y + 2 * r + 1)), g), (x, y)
        )

    def wheel(self, im, x, y, rad, theta):
        x, y, r = scale_box((x, y, rad), self.s)
        tile = im.crop((x - r, y - r, x + r, y + r))
        m = Image.new("L", tile.size)
        ImageDraw.Draw(m).ellipse((1, 1, 2 * r - 2, 2 * r - 2), fill=255)
        im.paste(
            tile.rotate(theta, B), (x - r, y - r), m.filter(ImageFilter.GaussianBlur(1))
        )

    def sky(self, im, t):
        for j, (x, y, k, f) in enumerate(self.stars):
            x = 800 * x
            y = y * (45 if x < 430 else 25) + 4
            if x < 155 or 575 < x < 710:
                continue
            self.glow(
                im,
                x,
                y,
                12 if j % 6 == 0 else 4,
                0.08 + wave(t * (0.4 + f * 0.66) + k * 7) ** 4,
                blue,
                True,
            )

    def flakes(self, im, t, box):
        d = ImageDraw.Draw(im, "RGBA")
        x, y, w, h = box
        for a, b, c, k in self.snow:
            xx = x + (w * a + t * (5 + k * 8) + 6 * sin(2 * t + 9 * c)) % w
            yy = y + (h * b + (21 + 40 * k) * t) % h
            r = 0.4 + k**3 * 1.6
            d.ellipse(
                scale_box((xx - r, yy - r, xx + r, yy + r), self.s),
                fill=(242, 248, 255, int(84 + 151 * c)),
            )

    def render(self, i):
        return self.picture((i + 0.5) / 24).tobytes()

    def picture(self, t):
        sec = t - self.keys[0][0]
        if self.i == 10:
            return bear_scene.frame(
                min(83, max(0, round(t * 24 - 0.5) - round(119.725 * 24)))
            )
        if self.i == 15:
            if t >= END_CARD_FULL:
                return self.base
            return Image.blend(
                self.previous,
                self.base,
                ease((t - END_CARD_IN) / (END_CARD_FULL - END_CARD_IN)),
            )
        im = (self.rink if self.i == 11 else self.base).copy()
        self.action(im, t, round(sec * 10) / 10)
        if self.i == 9:
            # Track the skaters at the same pace as their glide.
            f = self.glide_progress(t)
            x, y, w = (
                a + (b - a) * f for a, b in zip(self.keys[0][1:], self.keys[-1][1:])
            )
        else:
            x, y, w = edit.camera(self.keys, t)
        sw, sh = im.size
        ch = sw * 9 / 16
        left = max(0, min(1 - w, x - w / 2)) * sw
        top = (sh - ch) / 2 + max(0, min(1 - w, y - w / 2)) * ch
        im = im.resize(
            (W, H), L, box=(left, top, min(sw, left + w * sw), min(sh, top + w * ch))
        )
        if self.i == 1:
            f = max(0, min(1, (t - 0.3) / 0.65, (13.1 - t) / 0.7))
            if f:
                im.paste(
                    edit.TITLE,
                    (0, H - edit.TITLE.height),
                    edit.TITLE.getchannel("A").point(lambda a: round(a * f)),
                )
            if t < 0.8:
                im = Image.blend(edit.black, im, t / 0.8)
        return im

    def action(self, im, t, u):
        i = self.i
        rep = lambda *args, **kw: self.replace(im, *args, **kw)
        glow = lambda *args, **kw: self.glow(im, *args, **kw)
        fan = lambda x, y, r: self.wheel(im, x, y, r, u * 237)
        if i in (1, 14):
            if i == 1:
                self.workshop.draw(im, t, u)
                # Small glints on the existing stars, confined to the window panes.
                for j, (x, y) in enumerate(
                    [
                        (np.float64(13.9), np.float64(120.6)),
                        (np.float64(59.3), np.float64(87.6)),
                        (np.float64(93.3), np.float64(68.4)),
                        (np.float64(96.7), np.float64(105.3)),
                        (np.float64(138.3), np.float64(82.8)),
                        (np.float64(148.3), np.float64(115.8)),
                        (np.float64(253.6), np.float64(121.1)),
                        (np.float64(299.0), np.float64(98.1)),
                        (np.float64(359.8), np.float64(61.2)),
                        (np.float64(374.6), np.float64(83.3)),
                        (np.float64(389.5), np.float64(52.6)),
                        (np.float64(408.6), np.float64(60.3)),
                        (np.float64(420.1), np.float64(84.2)),
                        (np.float64(451.2), np.float64(75.6)),
                        (np.float64(491.4), np.float64(90.0)),
                        (np.float64(536.4), np.float64(121.5)),
                        (np.float64(609.6), np.float64(117.2)),
                        (np.float64(654.1), np.float64(78.5)),
                        (np.float64(671.8), np.float64(100.0)),
                        (np.float64(709.1), np.float64(86.6)),
                        (np.float64(742.6), np.float64(98.6)),
                    ]
                ):
                    shimmer = wave(t * (0.22 + 0.035 * (j % 6)) + j * 0.382) ** 6
                    glow(x, y, 7 + j % 4, 0.04 + 0.45 * shimmer, blue, True)
            else:
                # "All" is the only pose change. The card inherits this hold.
                if t < 148.013:
                    im.paste(self.bowed)
                else:
                    for j, x in enumerate([94, 164, 235, 305, 524, 597, 667, 741]):
                        for k in [-8, 8]:
                            glow(
                                x + k,
                                238,
                                13,
                                0.15
                                + 0.75 * pulse(t, 148.24, 0.42)
                                + 0.3 * wave(t * 1.8 + j * 0.05),
                                red,
                            )
            for j, (x, y) in enumerate(
                [
                    (93, 7),
                    (171, 24),
                    (219, 9),
                    (285, 42),
                    (333, 35),
                    (380, 12),
                    (426, 10),
                    (456, 26),
                    (515, 41),
                    (568, 23),
                    (587, 8),
                    (711, 7),
                ]
            ):
                glow(x, y, 17, 0.66 * wave(t * 1.25 - j * 0.13) ** 2, gold, True)
            for j in range(24):
                y = 105 + j * 3.6
                glow(
                    400 + (y - 77) * 0.33 * sin(9 * j),
                    y,
                    10,
                    0.92 * wave(0.92 * t + j * 0.21) ** 4,
                    gold,
                    True,
                )
            phase = t if i == 1 else t - 140.7
            glow(
                400,
                85,
                45,
                0.13
                + (0.46 if i == 1 else 1.32)
                * (pulse(phase, 11.62) + pulse(phase, 12.38)),
                gold,
                True,
            )
        elif i == 2:
            if t < 20.585:
                rep("lower", (332, 83, 545, 386), 9)
                rep("lower", (526, 30, 761, 304), 10)
                if any(s < t < s + 0.16 for s in [15.4, 18.7]):
                    rep("lower", (212, 96, 336, 196), 9)
                centers = [(411, 269), (448, 269)]
            elif t > 26.42 and t < 31.96:
                im.paste(self.poses["reach"])
                centers = [(420, 283), (453, 281)]
                glow(542, 218, 28, 0.7 * wave(t * 1.8), gold, True)
            else:
                centers = [(403, 267), (440, 270)]
                for x, y in [(417, 192), (453, 200)]:
                    glow(x, y, 26, 0.22 + 0.6 * wave(t * 1.6), gold, True)
                if 23.79 < t < 26.42:
                    rep(None, (469, 215, 536, 372), 5, angle=5 * sin(u * 14))
                    glow(508, 268, 32, pulse(t, 24.85, 0.5), gold, True)
            for x, y in centers:
                fan(x, y, 15)
                glow(x, y, 34, (0.25 + 0.32 * wave(t * 2)) * ease(t - 17.6), red)
            for j, (x, y) in enumerate(
                [
                    (291, 33),
                    (352, 39),
                    (410, 31),
                    (467, 11),
                    (518, 15),
                    (579, 75),
                    (634, 45),
                    (674, 19),
                ]
            ):
                glow(x, y, 17, wave(1.28 * t - j * 0.14) * 0.75, gold, True)
        elif i == 3:
            if t < 43.38 and int(u * 10) % 4 < 2:
                rep("type", (59, 219, 185, 287), 4)
            if t < 43.5:
                for j in range(4):
                    y = 217 + ((j * 11 + round(u * 10) * 3) % 40)
                    rep(None, (195, y - 5, 232, y + 6), 2, dy=-3)
            if t > 43.54:
                rep(
                    "type",
                    (335, 99, 465, 225),
                    8,
                    angle=3 * sin(8 * u) if t < 45 else 0,
                )
                if t < 45.12:
                    glow(303, 216 + 71 * ease((t - 43.6) / 1.37), 16, 0.45, gold, True)
            if t < 45.85 or 46.22 < t < 46.58 or t > 47.5:
                rep("type", (490, 93, 726, 325), 7)
            for j, (x, y) in enumerate(
                [(115, 190), (141, 189), (357, 195), (388, 198)]
            ):
                glow(x, y, 17, 0.58 * wave(t * 2.3 - j * 0.04))
            for x in [367, 399, 556, 584]:
                fan(x, 246, 10)
            glow(504, 97, 23, wave(t * 0.67), gold, True)
        elif i == 4:
            if t > 51.95:
                rep("teach", (300, 8, 507, 191), 9)
            if t > 65.08:
                rep("teach", (548, 30, 748, 326), 10)
                rep(None, (535, 274, 590, 343), 3)
            # The teacher taps once. Isolate the arms so the pupils'
            # hats, torsos and feet never move with the pointer.
            if not 55.52 <= t < 56.20:
                rep("teach", (317, 228, 429, 299), 3)
                rep(None, (383, 278, 433, 308), 2)
            else:
                glow(405, 249, 14, 0.85 * pulse(t, 55.65), gold, True)
            if t < 57.50:
                for x in (369, 445, 522):
                    top = 295 if x == 369 and not 55.52 <= t < 56.20 else 286
                    area = scale_box((x - 18, top, x + 15, 352), self.s)
                    im.paste(self.arms_down.crop(area), area[:2])
            for j, x in enumerate((369, 445, 522)):
                for offset in (20, 36):
                    glow(x + offset, 305, 9, 0.42 * wave(t * 2 - j * 0.24))
            for x in [275, 310]:
                fan(x, 311, 14)
            glow(543, 353, 19, 0.24 * wave(t * 1.4), gold)
        elif i == 5:
            for x in [597, 645]:
                fan(x, 146, 19)
            for j, (x, y) in enumerate(
                [
                    (199, 111),
                    (271, 90),
                    (360, 82),
                    (413, 55),
                    (481, 88),
                    (544, 65),
                    (742, 51),
                    (779, 68),
                ]
            ):
                glow(x, y, 13, 0.94 * wave(t * 1.23 + j * 0.31) ** 3, red, True)
            for j in range(13):
                x = 312 + 36 * j
                glow(x, 191, 18, 0.36 * wave(t * 2 - j * 0.16), red)
                for k in range(3):
                    glow(
                        x + sin(t * 6 + j + k) * 4,
                        271 + k * 19,
                        13,
                        wave(t * 1.65 - j * 0.4 + k * 0.1) * 0.27,
                        red,
                    )
            for x in (599, 634):
                glow(x, 87, 21, 0.26 + 0.48 * wave(t * 1.5), red)
            self.sky(im, t)
            if t >= 86.700:  # "snow"
                rep("down", (-15, 113, 299, 369), 8)
        elif i == 6:
            im.paste(self.exit_poses[int(t >= 101.276)])
            for x in [532, 561]:
                fan(x, 224, 11)
            for x, y in [(526, 167), (553, 161)]:
                glow(x, y, 21, 0.5 * wave(t * 1.6))
            glow(673, 152, 53, 0.12 + 0.13 * wave(0.67 * t))
            for j in range(4):
                glow(545 + j * 49, 33, 14, 0.42 * wave(t - j * 0.2), gold, True)
        elif i in (7, 8):
            if i == 7:
                beat = (u / 0.86) % 1
                if beat < 0.52 and u < 5.9:
                    rep("step", (113, -14, 465, 400), 5)
                if 0.45 < beat < 0.97:
                    rep("step", (451, 153, 794, 388), 4)
                if u < 4.2 and beat < 0.52:
                    rep(None, (338, 168, 470, 374), 4)
                if u < 4.2 and beat < 0.52:
                    rep("step", (315, 306, 392, 391), 4)
                if beat > 0.52:
                    glow(372, 327, 21, pulse(beat, 0.68, 0.11), gold, True)
            else:
                self.kick_line(im, t)

            for j, x in enumerate([20, 132, 267, 540, 668, 781]):
                glow(
                    x, 414, 38, 0.15 + 0.63 * wave(t * 1.16 - j * 0.09) ** 3, gold, True
                )
            glow(54, 266, 15, 0.76 * pulse(u, 4.54), gold, True)
        elif i in (9, 11):
            self.skate(im, t)
        elif i == 12:
            self.lane(im, u)
            if t > 139.62:
                rep("lift", (419, 84, 659, 365), 6)
            for x in (519, 564):
                fan(x, 268, 18)
            glow(487, 87, 45, 0.13 + 0.06 * wave(t))
            glow(652, 242, 16, 0.6 * wave(t * 1.1), red, True)
            if t > 141.35:
                glow(498, 201, 14, pulse(t, 141.83), gold, True)
            self.flakes(im, t, (17, 42, 362, 298))
        elif i == 13:
            if u >= 1.65:
                rep("alarm", (429, 33, 817, 389), 8)
            for x, y in [(566, 185), (602, 194)]:
                glow(
                    x,
                    y,
                    28,
                    0.22 + 0.55 * pulse(u, 0.34, 0.27) + 0.21 * wave(1.3 * t),
                    red,
                    True,
                )
            for x in (551, 610):
                fan(x, 275, 23)
            if 1.23 < u < 2.72:
                rep(
                    None,
                    (267, 292, 432, 409),
                    7,
                    angle=7 * sin(12 * (u - 1.2)) * exp(-2 * (u - 1.2)),
                )
            self.flakes(im, t, (17, 42, 362, 251))
            glow(493, 81, 45, 0.13 + 0.06 * wave(t))

    def silhouette(self, source, pts):
        a = Image.new("L", source.size)
        ImageDraw.Draw(a).polygon([scale_box(pt, self.s) for pt in pts], fill=255)
        bounds = a.getbbox()
        sprite = source.crop(bounds)
        matte = a.crop(bounds).filter(ImageFilter.GaussianBlur(self.s * 1.25))
        sprite.putalpha(matte)
        return sprite, bounds

    def prepare_dark_rink(self):
        # Use the complete unbroken track. The foreground matte skirts the
        # old, much narrower right loop, preserving just the cable and snow.
        rink = self.poses["background"].copy()
        front = Image.new("L", rink.size)
        edge = [
            (0, 398), (431, 398), (495, 385), (546, 378), (554, 362),
            (569, 359), (586, 353), (605, 350), (624, 353), (635, 361),
            (652, 352), (700, 343), (744, 318), (688, 200),
            (800, 184), (800, 451), (0, 451),
        ]
        ImageDraw.Draw(front).polygon([scale_box(p, self.s) for p in edge], 255)
        rink.paste(self.base, (0, 0), front.filter(ImageFilter.GaussianBlur(3 * self.s)))

        # Use the smiling pose on the original unlit set.
        joy = self.folder / "joy.png"
        artwork = self.base
        if joy.exists():
            with Image.open(joy) as source:
                artwork = source.convert("RGB")
            if artwork.size != self.base.size:
                raise ValueError("08.3 joy pose must match the framing reference")

        # Follow the scarf tips, raised skates and supporting blades closely.
        outline = [
            (71, 164), (66, 60), (166, 74), (245, 86), (227, 64),
            (147, 78), (157, 16), (207, 6), (258, 21), (301, 82),
            (331, 54), (366, 36), (433, 44), (461, 64), (519, 59),
            (516, 106), (459, 155), (457, 215), (562, 281),
            (606, 294), (599, 215), (622, 210), (649, 217), (695, 229),
            (725, 244), (719, 286), (707, 297), (772, 275), (802, 291),
            (793, 318), (726, 341), (777, 354), (808, 338), (852, 384),
            (846, 401), (794, 396), (764, 409), (712, 415), (727, 487),
            (740, 493), (736, 504), (675, 519), (670, 505), (682, 480),
            (675, 450), (623, 410), (606, 349), (553, 322), (522, 325),
            (427, 281), (400, 351), (351, 394), (302, 458), (321, 514),
            (308, 543), (210, 518), (217, 504), (225, 500), (229, 435),
            (240, 374), (172, 330), (117, 308), (88, 307), (39, 322),
            (24, 309), (77, 229), (139, 238), (186, 215), (261, 212),
            (151, 174), (151, 137), (191, 124), (232, 129), (199, 115),
            (144, 123), (101, 153),
        ]
        s = self.s / 2
        matte = Image.new("L", self.base.size)
        def paint(target, points, value):
            ImageDraw.Draw(target).polygon(
                [scale_box((x + 62, y + 194), s) for x, y in points], value
            )
        paint(matte, outline, 255)
        for gap in [
            [(247, 503), (277, 514), (274, 523), (244, 515)],
            [(285, 517), (301, 520), (303, 531), (282, 525)],
            [(700, 498), (717, 491), (718, 501), (699, 506)],
            [(791, 339), (807, 354), (816, 371), (778, 354)],
        ]:
            paint(matte, gap, 0)
        bounds = matte.getbbox()
        sprite = artwork.crop(bounds)
        r, g, b = np.asarray(sprite, dtype=np.int16).transpose(2, 0, 1)
        alpha = np.array(matte.crop(bounds))
        # Keep the moonlit blue shadows inside the adult's white boot.
        keep = Image.new("L", self.base.size)
        paint(keep, [(240, 440), (297, 457), (300, 478), (309, 494),
               (300, 516), (231, 486), (234, 460)], 255)
        alpha[(b-r > 46) & (r < 105) & (np.asarray(keep.crop(bounds)) == 0)] = 0
        sprite.putalpha(Image.fromarray(alpha).filter(ImageFilter.GaussianBlur(0.85)))
        # Frame the pair consistently throughout the pass, allowing headroom at the apex.
        self.pair_scale = 0.90
        self.gliders = sprite.convert("RGBa").resize(
            scale_box(sprite.size, self.pair_scale), L
        )
        self.blade = tuple(self.pair_scale * p for p in
                           (325 * s - bounds[0], 721 * s - bounds[1]))
        self.rink = rink

    def dark_glide(self, im, t):
        # 08.3 at 24 fps. Keep touchdown on the orchestral accent.
        frame = int(t * 24) - round(self.keys[0][0] * 24)
        takeoff, landing, height = 26, 42, 75
        flight = min(1, max(0, (frame - takeoff) / (landing - takeoff)))
        lift = 4 * height * flight * (1 - flight)

        # Carry speed along the diagonal, then ease into the wide.
        f = min(1, max(0, frame / 79))
        progress = 0.62 * f + 0.38 * ease((frame - 12) / 44)
        x = 195 + 162 * progress
        y = 357 - 10 * progress - 15 * progress**2
        cy = 299 + 9 * (1 - progress) ** 3
        dx, dy = 222 * self.pair_scale, 13 * self.pair_scale
        theta = asin((y - cy) / (dx**2 + dy**2)**0.5) - atan2(dy, dx)
        c, sn = cos(theta), sin(theta)
        # The blade shadows follow the ice even when the bears leave it.
        s = self.s
        d = ImageDraw.Draw(im, "RGBA")
        for bx, by, w, slope in [(x, y, 25, 2), (x + dx * c - dy * sn, cy, 16, -5)]:
            for k in range(4):
                d.line(
                    scale_box((bx - w, by - slope + k, bx + w, by + slope + k), s),
                    fill=(1, 11, 34, round((105 - 23 * k) * (1 - 0.82 * lift / height))),
                    width=round(2.5 * s),
                )
            for hit, strength in [(takeoff, 0.6), (landing, 1)]:
                age = (frame - hit) / 10
                if 0 <= age < 1:
                    for j in range(32):
                        px = bx - w / 2 - age * (23 + 19 * sin(j * 5)) + 7 * sin(j * 2)
                        py = by - 4 * age * (1 - age) * strength * (
                            4 + 14 * cos(j * 9) ** 2
                        )
                        d.ellipse(
                            scale_box((px, py, px + 1.2, py + 1.2), s),
                            fill=(209, 234, 255, round(204 * (1 - age))),
                        )
        self.place_skaters(im, x, y - lift, c, sn, (181, 316, 495, 334))

    def glide_progress(self, t):
        start, end = self.keys[0][0], self.keys[-1][0]
        f = min(1, max(0, (t - start) / (end - start)))
        # Enter and leave already gliding, with a gentle acceleration in between.
        return 0.75 * f + 0.25 * ease(f)

    def prepare_glide(self):
        # Trace the joined stride, including the gaps under the boots. Coordinates
        # are in the 1600-wide reference, relative to the crop at (140, 246).
        outline = [
            (20, 128), (25, 45), (54, 27), (102, 65), (183, 83),
            (226, 107), (198, 64), (162, 55), (111, 56), (129, 6),
            (177, 1), (215, 13), (247, 54), (274, 114), (304, 102),
            (331, 65), (404, 58), (445, 79), (491, 91), (484, 127),
            (450, 172), (422, 184), (411, 221), (498, 296), (570, 279),
            (607, 208), (657, 202), (716, 234), (716, 298), (674, 321),
            (740, 356), (739, 388), (699, 388), (657, 374), (666, 401),
            (657, 425), (668, 437), (671, 473), (597, 472), (593, 484),
            (517, 476), (519, 466), (527, 454), (530, 419), (508, 398),
            (500, 361), (529, 335), (491, 350), (452, 341), (363, 279),
            (321, 316), (358, 340), (357, 373), (321, 418), (337, 437),
            (343, 466), (339, 484), (246, 478), (242, 494), (224, 499),
            (132, 489), (134, 479), (150, 478), (153, 459), (144, 452),
            (155, 403), (169, 376), (134, 372), (97, 347), (82, 311),
            (105, 257), (151, 232), (115, 229), (65, 250), (20, 236),
            (24, 189), (118, 159), (230, 165), (172, 137), (83, 118),
        ]
        s = self.s / 2
        matte = Image.new("L", self.base.size)
        pen = ImageDraw.Draw(matte)

        def polygon(points, value):
            pen.polygon([scale_box((x + 140, y + 246), s) for x, y in points], value)

        polygon(outline, 255)
        for gap in [
            [(231, 429), (227, 408), (260, 375), (245, 434), (245, 457)],
            [(162, 469), (178, 471), (178, 481), (159, 480)],
            [(188, 473), (229, 474), (232, 488), (188, 484)],
            [(264, 457), (300, 461), (299, 474), (258, 469)],
            [(310, 463), (330, 462), (334, 476), (310, 475)],
            [(595, 449), (587, 432), (607, 393)],
            [(540, 460), (551, 462), (551, 469), (536, 467)],
            [(562, 464), (585, 465), (587, 474), (562, 472)],
            [(599, 451), (625, 455), (624, 465), (597, 462)],
            [(633, 456), (656, 455), (660, 466), (633, 465)],
        ]:
            polygon(gap, 0)
        bounds = matte.getbbox()
        sprite = self.poses["stride"].crop(bounds)
        r, g, b = np.asarray(sprite, dtype=np.int16).transpose(2, 0, 1)
        alpha = np.array(matte.crop(bounds))
        alpha[(b - r > 28) & (r < 155)] = 0
        sprite.putalpha(Image.fromarray(alpha).filter(ImageFilter.GaussianBlur(0.85)))
        # One fixed bearing aligns the two near blades with the diagonal.
        self.gliders = sprite.convert("RGBa")
        self.blade = (330 * s - bounds[0], 741 * s - bounds[1])

    def glide(self, im, t):
        f = self.glide_progress(t)
        # Near blade travels from the front of the left loop to the crossing.
        # The cub leads it by 180 units along the same groove.
        x, y = 170 + 132 * f, 377 - 22 * f
        theta = 11 * pi / 180
        c, sn = cos(theta), sin(theta)
        s = self.s
        # Each skate carries its own contact shadow and a small dusting of ice.
        d = ImageDraw.Draw(im, "RGBA")
        for dx, dy, radius in [(0, 0, 27), (49, -7, 23), (183, -8, 19), (220, -12, 18)]:
            bx, by = x + dx * c + dy * sn, y - dx * sn + dy * c
            for k in range(3):
                w = radius + 2 * k
                d.line(
                    scale_box((bx - w, by + 3 + k, bx + w, by - 3 + k), s),
                    fill=(5, 14, 37, 94 - 25 * k),
                    width=round(2.5 * s),
                )
            for j in range(14):
                age = (t * 1.8 + j * 0.37) % 1
                px = bx - radius - age * (11 + 5 * sin(j * 4))
                py = by + 3 + 2 * age - 16 * age * (1 - age) * sin(j * 7) ** 2
                d.ellipse(
                    scale_box((px, py, px + 1, py + 1), s),
                    fill=(219, 236, 255, round(176 * (1 - age))),
                )
        self.place_skaters(im, x, y, c, sn, (149, 264, 421, 269))

    def place_skaters(self, im, x, y, c, sn, rect):
        s = self.s
        dx, dy, w, h = rect
        # Sample the rigid pose once at subpixel precision to avoid stepping.
        left, top = round((x - dx) * s), round((y - dy) * s)
        ox, oy = left - x * s, top - y * s
        pose = self.gliders.transform(
            (round(w * s), round(h * s)),
            Image.Transform.AFFINE,
            (
                c,
                -sn,
                self.blade[0] + c * ox - sn * oy,
                sn,
                c,
                self.blade[1] + sn * ox + c * oy,
            ),
            B,
        ).convert("RGBA")
        im.paste(pose, (left, top), pose)

    def skate(self, im, t):
        on = self.i == 9
        if on:
            self.replace(im, "background", (-8, 85, 466, 390), 10)
        self.sky(im, t)
        if on:
            for x in (608, 652):
                self.wheel(im, x, 126, 16, t * 250)
            for x in (613, 643):
                self.glow(im, x, 73, 16, 0.5 * wave(t * 1.3), red)
            self.glide(im, t)
        else:
            self.dark_glide(im, t)
        for j in range(17):
            a = j * 2.4
            self.glow(
                im,
                (289 + 251 * sin(a)) if on else (361 + 329 * sin(a)),
                (342 + 31 * sin(2 * a)) if on else (330 + 30 * sin(2 * a)),
                8,
                wave(t * 1.5 + j * 0.41) ** 6,
                blue,
                True,
            )
        if on:
            self.glow(im, 655, 360, 23, pulse(t, 119.38), gold, True)

    @lru_cache(1)
    def walkers(self):
        return [
            self.silhouette(self.base, pts)
            for pts in [
                [
                    (108, 198),
                    (117, 175),
                    (143, 169),
                    (163, 188),
                    (147, 208),
                    (157, 238),
                    (145, 249),
                    (141, 289),
                    (126, 295),
                    (116, 249),
                    (105, 240),
                    (114, 212),
                ],
                [
                    (171, 184),
                    (180, 163),
                    (188, 144),
                    (209, 140),
                    (232, 171),
                    (249, 178),
                    (258, 203),
                    (244, 236),
                    (235, 234),
                    (238, 253),
                    (223, 289),
                    (198, 299),
                    (184, 272),
                    (175, 241),
                    (181, 227),
                    (168, 218),
                    (176, 196),
                ],
                [
                    (260, 211),
                    (297, 210),
                    (298, 242),
                    (287, 249),
                    (294, 262),
                    (289, 295),
                    (267, 295),
                    (268, 271),
                    (265, 261),
                    (272, 249),
                    (260, 243),
                ],
            ]
        ]

    def lane(self, im, u):
        self.replace(im, "background", (88, 122, 309, 303), 6)
        s = self.s
        d = ImageDraw.Draw(im, "RGBA")
        for j, (sprite, b) in enumerate(self.walkers()):
            x0 = (b[0] + b[2]) / 2 / s
            y0 = b[3] / s

            def path(time):
                z = 1 / (1 + time * 0.096)
                return 198 + (x0 - 198) * z, 205 + (y0 - 205) * z, z

            x, y, z = path(u)
            for k in range(int(u * 2.25)):
                px, py, q = path(k / 2.25)
                px += (-1) ** k * q * [6, 11, 4][j]
                d.ellipse(
                    scale_box((px - 4 * q, py - q, px + 4 * q, py + 3 * q), s),
                    fill=(63, 64, 103, 126),
                )
            a = u * pi * 2.25 + j * 0.9
            w, h = round(sprite.width * z), round(sprite.height * z)
            actor = sprite.resize((w, h), L)
            if sin(a) > 0:
                legs = actor.crop((0, round(0.74 * h), w, h)).transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )
                actor.paste(legs, (0, h - legs.height))
            dx = round((x + z * 2 * sin(a)) * s - w / 2)
            dy = round((y - 3 * abs(sin(a)) * z) * s - h)
            d.ellipse(
                scale_box((x - 21 * z, y - 4 * z, x + 21 * z, y + 2 * z), s),
                fill=(38, 40, 87, 81),
            )
            im.paste(actor, (dx, dy), actor)

"""Retime the workshop take and splice it onto the existing Kling skating cut.

Run from the project with the environment used for render_animation.py.
"""

import json
import subprocess as sp
import tempfile
from pathlib import Path

from PIL import Image, ImageChops
from animation import lamp, pulse, gold
from edit import TITLE, black
from render_animation import ff, cuts, FPS, OUT, ROOT, verify, publish

TAKE = ROOT / "K01.mp4"
MASTER = OUT / "Skynet-Kling-08.mp4"
FULL = "Skynet-Kling-01-08.mp4"
PREVIEW = "Kling-01-Preview.mp4"
N = cuts[1]
assert N == 327 and FPS == 24

# Each triple is an output frame, source frame and rate in source frames per frame.
# The first visible seam, full opening and final held pose are pinned to the edit.
KNOTS = [
    (0, 0, 1.36),
    (75, 109, 1.55),
    (101, 157, 2.12),
    (117, 192, 1.33),
    (137, 207, 0.66),
    (326, 336, 0.72),
]


def position(i):
    for (a, x, v), (b, y, w) in zip(KNOTS, KNOTS[1:]):
        if i <= b:
            u = (i - a) / (b - a)
            return (
                x
                + (y - x) * u * u * (3 - 2 * u)
                + (b - a) * u * (1 - u) * ((1 - u) * v - u * w)
            )
    raise IndexError(i)


def compose(picture, i, source):
    t = (i + 0.5) / FPS
    # The closing star glints echo the pair in 09.3. Track the top of the tree.
    power = 0.46 * (pulse(t, 11.62) + pulse(t, 12.38))
    if power > 0.01:
        y = round(195 - 0.098 * source)
        bounds = (854, y - 106, 1066, y + 106)
        light = lamp(106, gold, True).point(lambda p: p * power)
        picture.paste(ImageChops.add(picture.crop(bounds), light), bounds)
    alpha = max(0, min(1, (t - 0.30) / 0.65, (13.1 - t) / 0.7))
    if alpha:
        matte = TITLE.getchannel("A").point(lambda p: round(p * alpha))
        picture.paste(TITLE, (0, 1080 - TITLE.height), matte)
    return Image.blend(black, picture, t / 0.8) if t < 0.8 else picture


def intro(path):
    verify(TAKE, 337)
    read = ff(
        "-i",
        TAKE,
        "-map",
        "0:v:0",
        "-vf",
        "scale=in_color_matrix=bt709:in_range=tv:out_range=full",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    )
    write = ff(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        FPS,
        "-i",
        "-",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        14,
        "-preset",
        "fast",
        "-threads:v",
        6,
        path,
    )
    with sp.Popen(read, stdout=sp.PIPE) as dec, sp.Popen(write, stdin=sp.PIPE) as enc:
        current = -1
        frame = None
        for i in range(N):
            s = position(i)
            # Retain crisp pose changes on the lid lift. Use adjacent exposures
            # to keep the slower, very low motion camera push smooth.
            if 89 <= i <= 120:
                s = round(s)
            target = min(336, int(s) + 1)
            while current < target:
                previous = frame
                frame = Image.frombytes(
                    "RGB", (1920, 1080), dec.stdout.read(1920 * 1080 * 3)
                )
                current += 1
            picture = Image.blend(previous, frame, max(0.0, min(1.0, s - current + 1)))
            enc.stdin.write(compose(picture, i, s).tobytes())
        enc.stdin.close()
        if dec.stdout.read() or dec.wait() or enc.wait():
            raise RuntimeError("Unexpected source length or encoder failure")
    verify(path, N)


def packets(path, stream):
    args = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        stream,
        "-show_packets",
        "-show_entries",
        "packet=pts,dts,duration,data_hash",
        "-show_data_hash",
        "sha256",
        "-of",
        "json",
        path,
    ]
    return json.loads(sp.check_output(args))["packets"]


def run(*args):
    sp.run(ff(*args), check=True)


def assemble(folder):
    verify(MASTER, cuts[-1])
    start, tail = folder / "start.mp4", folder / "tail.mp4"
    intro(start)
    run("-ss", N / FPS, "-i", MASTER, "-map", "0:v:0", "-c:v", "copy", tail)
    verify(tail, cuts[-1] - N)
    listing = folder / "join.ffconcat"
    listing.write_text(f"file 'start.mp4'\nduration {N / FPS:.6f}\nfile 'tail.mp4'\n")
    movie = folder / FULL
    preview = folder / PREVIEW
    run(
        "-copyts",
        "-f",
        "concat",
        "-safe",
        0,
        "-i",
        listing,
        "-i",
        MASTER,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "1:s:0",
        "-c",
        "copy",
        "-disposition:s:0",
        "0",
        "-movflags",
        "+faststart",
        movie,
    )
    verify(movie, cuts[-1])
    for stream in ["a", "s"]:
        assert packets(movie, stream) == packets(MASTER, stream), stream + " mismatch"
    v = packets(movie, "v")
    original = packets(MASTER, "v")
    assert sorted(p["pts"] for p in v) == sorted(p["pts"] for p in original)
    assert v[N:] == original[N:], "Changed video packets after opening"
    # Give the preview enough of the reverse shot to judge the cut to the vocal.
    run(
        "-i",
        movie,
        "-t",
        "18",
        "-map",
        "0:v",
        "-map",
        "0:a",
        "-c:v",
        "libx264",
        "-crf",
        16,
        "-preset",
        "veryfast",
        "-threads:v",
        5,
        "-af",
        "afade=t=out:st=17.8:d=0.2",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        preview,
    )
    verify(preview, 18 * FPS)
    for f in [movie, preview]:
        run("-xerror", "-i", f, "-map", "0:v", "-map", "0:a", "-f", "null", "-")
    for f in [movie, preview]:
        publish(f, OUT / f.name)
        print(f.name, "verified")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        assemble(Path(folder))

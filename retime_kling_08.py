"""Build the alternate ice sequence from K08.1-08.2.mp4, leaving the original cut intact.

Run with the same Python and FFmpeg installation as render_animation.py.
Frame numbers are zero based. This edit applies only to the 169-frame take.
"""

import math
import subprocess as sp
import tempfile
from pathlib import Path
from PIL import Image
from render_animation import ROOT, OUT, FPS, cuts, names, ff, verify, publish

MASTER = OUT / "Skynet-Animated.mp4"
TAKE = ROOT / "K08.1-08.2.mp4"
FULL = "Skynet-Kling-08.mp4"
PREVIEW = "Kling-08-Preview.mp4"

# Kling animated much of the close-up on twos. Keep each distinct pose,
# shorten the near-duplicate exposures and give the reactions time to read.
source = [
    0,
    *range(82),  # glide, one extra frame at rest
    82,
    82,
    83,
    83,
    84,
    84,
    84,
    85,
    85,
    85,
    86,
    87,  # brace
    *range(88, 114, 2),
    113,
    114,
    116,
    117,
    118,  # strain
    *range(119, 125),  # original flash and recoil at full speed
    *range(126, 160, 2),
    159,  # look back and power down
    160,
    161,
    161,
    162,
    162,
    163,
    163,
    164,
    164,
    165,
    165,
    166,
    166,
    167,
    167,
    *([168] * 15),  # hold the grin while the camera settles
]
assert len(source) == 167 and source == sorted(source)
assert [source[i] for i in (83, 95, 113, 137)] == [82, 88, 119, 160]
assert cuts[7:12] == [2661, 2790, 2873, 2957, 3037]


def replacement(dst):
    # One subpixel resampling pass on the original 4:2:0 planes for both the
    # 720p to 1080p conversion and the small push in from the shot list.
    decode = ff(
        "-i", TAKE, "-map", "0:v:0", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"
    )
    encode = ff(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "1920x1080",
        "-r",
        FPS,
        "-i",
        "-",
        "-ss",
        cuts[8] / FPS,
        "-t",
        len(source) / FPS,
        "-i",
        MASTER,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-c:v",
        "libx264",
        "-threads:v",
        4,
        "-crf",
        15,
        "-preset",
        "veryfast",
        "-force_key_frames",
        "expr:eq(n,83)",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        dst,
    )
    planes = [(1280, 720), (640, 360), (640, 360)]
    with (
        sp.Popen(decode, stdout=sp.PIPE) as reader,
        sp.Popen(encode, stdin=sp.PIPE) as writer,
    ):
        pos = -1
        for frame, target in enumerate(source):
            while pos < target:
                data = [reader.stdout.read(w * h) for w, h in planes]
                pos += 1
            z = 0.020 * (1 - math.cos(math.pi * max(0, frame - 83) / 83))
            for raw, (w, h) in zip(data, planes):
                box = (0.40 * w * z, 0.5 * h * z, w * (1 - 0.60 * z), h * (1 - 0.5 * z))
                plane = Image.frombytes("L", (w, h), raw)
                writer.stdin.write(
                    plane.resize(
                        (w * 3 // 2, h * 3 // 2), Image.Resampling.LANCZOS, box=box
                    ).tobytes()
                )
        writer.stdin.close()
        if reader.stdout.read() or reader.wait() or writer.wait():
            raise RuntimeError("Unexpected take length or encoder failure")
    verify(dst, len(source))


def assemble(tmp, preview):
    first, stop = (7, 11) if preview else (0, len(names))
    listing = tmp / "edit.ffconcat"
    with listing.open("w") as f:
        for i in range(first, stop):
            if i == 9:
                continue
            clip = tmp / "ice.mp4" if i == 8 else OUT / (names[i] + ".mp4")
            n = cuts[10 if i == 8 else i + 1] - cuts[i]
            verify(clip, n)
            print(f"file '{clip}'\nduration {n / FPS:.9f}", file=f)
    dst = tmp / (PREVIEW if preview else FULL)
    n = cuts[stop] - cuts[first]
    mix = (
        [
            "-af",
            f"atrim=start_sample={cuts[first] * 2000}:end_sample={cuts[stop] * 2000},asetpts=PTS-STARTPTS",
            "-c:a",
            "aac",
            "-b:a",
            "320k",
        ]
        if preview
        else ["-map", "1:s:0", "-c:a", "copy", "-c:s", "copy", "-disposition:s:0", "0"]
    )
    sp.run(
        ff(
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
            "-c:v",
            "copy",
            *mix,
            "-movflags",
            "+faststart",
            dst,
        ),
        check=True,
    )
    verify(dst, n)
    pts = sp.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            dst,
        ]
    ).split()
    if len(pts) != n or any(
        abs(x - i / FPS) > 0.0001 for i, x in enumerate(sorted(map(float, pts)))
    ):
        raise ValueError(
            "Discontinuous video timeline",
            len(pts),
            sorted(map(float, pts))[:3],
            sorted(map(float, pts))[-3:],
        )
    sp.run(
        ff("-xerror", "-i", dst, "-map", "0:v", "-map", "0:a", "-f", "null", "-"),
        check=True,
    )
    if not preview:
        for stream in ["0:a", "0:s"]:

            def digest(path):
                return sp.check_output(
                    ff("-i", path, "-map", stream, "-c", "copy", "-f", "hash", "-")
                )

            if digest(dst) != digest(MASTER):
                raise ValueError(f"{stream} mismatch")
    print(dst.name, n, "frames checked", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        tmp = Path(folder)
        replacement(tmp / "ice.mp4")
        assemble(tmp, True)
        assemble(tmp, False)
        for filename in (PREVIEW, FULL):
            publish(tmp / filename, OUT / filename)

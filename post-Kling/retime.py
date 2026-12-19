"""Recreate selected synchronized shots from their corresponding original takes."""

import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from dance import kicks, tap
from scenes import jump, mask, opening, payroll, window, workshop

from render_animation import ROOT, cuts, ff, names, verify

# Timeline index, source name, width, height, source frames, rendering function.
TAKES = {
    "01": (0, "001.mp4", 1920, 1080, 337, opening),
    "06": (5, "006-job-loss.mp4", 1920, 1080, 337, payroll),
    "07.1": (6, "K07.1.mp4", 1280, 720, 169, tap),
    "07.2": (7, "K07.2.mp4", 1280, 720, 145, kicks),
    "08.3": (10, "008-3-jump.mp4", 1280, 720, 193, jump),
    "09.1": (11, "009-1.mp4", 1920, 1080, 409, window),
    "09.2": (12, "009-2.mp4", 1920, 1080, 97, mask),
    "09.3": (13, "009.3.mp4", 1920, 1080, 193, workshop),
}


def decode(source, scratch, width, height, count, rgb=False):
    path = scratch / "take.raw"
    filters = (
        ["-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=full"] if rgb else []
    )
    sp.run(
        ff(
            "-xerror",
            "-i",
            source,
            "-map",
            "0:v:0",
            *filters,
            "-pix_fmt",
            "rgb24" if rgb else "yuv420p",
            "-f",
            "rawvideo",
            path,
        ),
        check=True,
    )
    shape = (count, height, width, 3) if rgb else (count, height * 3 // 2, width)
    if path.stat().st_size != np.prod(shape):
        raise ValueError(f"Unexpected source size or duration for {source}")
    return np.memmap(path, "uint8", "r", shape=shape)


def encode(stage, master, index, generate):
    count = cuts[index + 1] - cuts[index]
    output = stage / (names[index] + ".mp4")
    rgb = index == 0
    dance = index in (6, 7)
    track = ROOT / "audio-final.m4a" if dance else master
    filters = (
        ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"]
        if rgb
        else []
    )
    cmd = ff(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24" if rgb else "yuv420p",
        "-s",
        "1920x1080",
        "-r",
        24,
        "-i",
        "-",
        "-ss",
        cuts[index] / 24,
        "-t",
        count / 24,
        "-i",
        track,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:a",
        "aac",
        "-b:a",
        "256k" if dance else "288k",
        "-movflags",
        "+faststart",
        *filters,
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-c:v",
        "libx264",
        "-crf",
        14,
        "-preset",
        "fast",
        "-threads:v",
        6 if rgb else 4 if dance else 5,
        output,
    )
    with sp.Popen(cmd, stdin=sp.PIPE) as proc, ThreadPoolExecutor(3) as pool:
        for start in range(0, count, 12):
            for buf in pool.map(generate, range(start, min(start + 12, count))):
                proc.stdin.write(buf)
        proc.stdin.close()
        if proc.wait():
            raise sp.CalledProcessError(proc.returncode, cmd)
    verify(output, count)
    print(f"Rendered {output.name}, {count} frames", flush=True)


def walking_plate(source, scratch):
    """Restore the 82 in-between poses used by the final 09.1 window shot."""
    path = scratch / "walk.yuv"
    # The puppets move on twos. Three samples per pose preserve the footfalls
    # when the 54-frame opening is stretched over 165 timeline frames.
    filters = (
        "select='not(mod(n,2))',setpts=N/(12*TB),"
        "minterpolate=fps=36:mi_mode=mci:mc_mode=aobmc:"
        "me_mode=bidir:vsbmc=1:search_param=32"
    )
    sp.run(
        ff(
            "-i",
            source,
            "-an",
            "-vf",
            filters,
            "-frames:v",
            82,
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            path,
        ),
        check=True,
    )
    if path.stat().st_size != 82 * 1920 * 1620:
        raise ValueError("Incomplete 09.1 walking plate")
    return path


def extract_ice(index, stage, master):
    """Split the synchronized glide and plug at their original frame boundary."""
    start = cuts[index] / 24
    count = cuts[index + 1] - cuts[index]
    dest = stage / (names[index] + ".mp4")
    with TemporaryDirectory(dir=stage) as tmp:
        video = Path(tmp) / "ice.mp4"
        sp.run(
            ff(
                "-ss",
                start,
                "-i",
                master,
                "-map",
                "0:v:0",
                "-c:v",
                "copy",
                "-frames:v",
                count,
                video,
            ),
            check=True,
        )
        verify(video, count)
        sp.run(
            ff(
                "-i",
                video,
                "-ss",
                start,
                "-t",
                count / 24,
                "-i",
                master,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-b:a",
                "288k",
                "-movflags",
                "+faststart",
                "-c:v",
                "copy",
                dest,
            ),
            check=True,
        )
    verify(dest, count)


def render(shot, stage, master, shots):
    if shot in ("08.1", "08.2"):
        extract_ice(8 if shot == "08.1" else 9, stage, master)
        return
    index, name, w, h, count, recipe = TAKES[shot]
    source = (ROOT if index in (6, 7) else shots / "sources") / name
    with TemporaryDirectory(dir=stage) as tmp:
        raw = decode(source, Path(tmp), w, h, count, index == 0)

        def make(i, generate):
            encode(stage, master, i, generate)

        if shot == "09.3":
            recipe(
                raw, make, shots / "old" / "before-009.3-retake" / (names[14] + ".mp4")
            )
        elif shot == "09.1":
            recipe(raw, make, walking_plate(source, Path(tmp)))
        else:
            recipe(raw, make)

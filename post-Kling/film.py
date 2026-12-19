"""Assemble or verify the approved Skynet cut without changing its sources."""

import argparse
import json
import os
import subprocess as sp
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from render_animation import FPS, OUT, ROOT, cuts, ff, names, verify  # noqa: E402

FINAL = OUT / "final"
MASTER = OUT / "Skynet-Kling-01-08.mp4"
MOVIE = "Skynet-Kling-Final.mp4"
SHOTS = (
    "01",
    "02",
    "03",
    "04",
    "05",
    "06",
    "07.1",
    "07.2",
    "08.1",
    "08.2",
    "08.3",
    "09.1",
    "09.2",
    "09.3",
    "10",
)


def captions_off(film):
    """Clear the enabled bit only on the single MP4 subtitle track."""
    with film.open("r+b") as f:

        def boxes(lo, hi):
            while lo < hi:
                f.seek(lo)
                size = int.from_bytes(f.read(4), "big")
                kind = f.read(4)
                if size < 8 or lo + size > hi:
                    raise ValueError(f"Unexpected MP4 box at {lo}")
                yield kind, lo + 8, lo + size
                lo += size

        def box(bounds, kind):
            return next((p, q) for k, p, q in boxes(*bounds) if k == kind)

        moov = box((0, film.stat().st_size), b"moov")
        subs = []
        for k, p, q in boxes(*moov):
            if k != b"trak":
                continue
            h, _ = box(box((p, q), b"mdia"), b"hdlr")
            f.seek(h + 8)
            if f.read(4) in (b"sbtl", b"text", b"subt"):
                t, _ = box((p, q), b"tkhd")
                subs.append(t + 3)
        if len(subs) != 1:
            raise ValueError("Expected one subtitle track")
        f.seek(subs[0])
        flag = f.read(1)[0]
        f.seek(subs[0])
        f.write(bytes([flag & 254]))


def clips(directory):
    for i, name in enumerate(names):
        path = directory / (name + ".mp4")
        count = cuts[i + 1] - cuts[i]
        verify(path, count)
        yield path, count


def join(directory, master):
    """Stream-copy the 15 pictures with the continuous mix and timed lyrics."""
    listing = directory / "cut.ffconcat"
    with listing.open("x") as f:
        for path, count in clips(directory):
            print(f"file '{path.name}'\nduration {count / FPS:.9f}", file=f)
    film = directory / MOVIE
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
            master,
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
            film,
        ),
        check=True,
    )
    captions_off(film)
    return film


def frames(path):
    data = sp.check_output(
        ff(
            "-xerror",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "framecrc",
            "-",
        )
    ).decode()
    rows = [s.split(",") for s in data.splitlines() if not s.startswith("#")]
    for i, row in enumerate(rows):
        if tuple(map(int, row[2:5])) != (i, 1, 1920 * 1080 * 3 // 2):
            raise ValueError(f"{path}, unexpected frame {i}")
    return [row[5].strip() for row in rows]


def audio_hash(path):
    return sp.check_output(
        ff("-i", path, "-map", "0:a:0", "-c", "copy", "-f", "hash", "-")
    )


def validate(film, directory, master):
    verify(film, cuts[-1])
    v, a, s = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", film]
        )
    )["streams"]
    if (
        float(v["duration"]),
        float(a["duration"]),
        a["channels"],
        s["disposition"]["default"],
    ) != (160, 160, 2, 0):
        raise ValueError(
            "Expected 160 seconds of picture and stereo audio with captions off"
        )
    if audio_hash(film) != audio_hash(master):
        raise ValueError("Audio differs from the continuous mix")
    subt = (
        sp.check_output(ff("-i", film, "-map", "0:s:0", "-f", "srt", "-"))
        .decode()
        .strip()
    )
    if subt != (ROOT / "Lyrics.srt").read_text().strip():
        raise ValueError("Caption text or timing differs from Lyrics.srt")
    full = frames(film)
    if len(full) != cuts[-1]:
        raise ValueError("Unexpected frame count")
    for i, (path, count) in enumerate(clips(directory)):
        if frames(path) != full[cuts[i] : cuts[i + 1]]:
            raise ValueError(f"Mismatch in shot {SHOTS[i]}")
    print(
        f"Verified {len(names)} shots, {len(full)} frames, stereo mix and {subt.count('-->')} captions."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "verify", "render"])
    parser.add_argument(
        "--shots", type=Path, default=FINAL, help="Directory of synchronized shots"
    )
    parser.add_argument(
        "--master",
        type=Path,
        default=MASTER,
        help="Movie with the final mix and lyrics",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New movie for build, new directory for render, or movie to verify",
    )
    parser.add_argument(
        "--retime",
        nargs="+",
        choices=[
            "01",
            "06",
            "07.1",
            "07.2",
            "08.1",
            "08.2",
            "08.3",
            "09.1",
            "09.2",
            "09.3",
        ],
        help="Recreate shots from the selected takes, including the card with 09.3",
    )
    args = parser.parse_args()
    if args.action == "verify":
        if args.retime:
            parser.error("verify reads existing files only")
        validate(args.output or args.shots / MOVIE, args.shots, args.master)
        return
    if args.action == "render" and (not args.output or not args.retime):
        parser.error("render needs --output DIRECTORY and --retime SHOT ...")
    target = args.output or OUT / "Skynet-Kling-Rebuilt.mp4"
    if target.exists():
        parser.error(f"Choose a new path. {target} already exists.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix="kling-") as tmp:
        stage = Path(tmp)
        if args.retime:
            from retime import render

            for shot in dict.fromkeys(args.retime):
                render(shot, stage, args.master, args.shots)
        if args.action == "render":
            target.mkdir()
            for path in stage.glob("*.mp4"):
                os.link(path, target / path.name)
        else:
            for name in names:
                dest = stage / (name + ".mp4")
                if not dest.exists():
                    dest.symlink_to((args.shots / dest.name).resolve(strict=True))
            film = join(stage, args.master)
            validate(film, stage, args.master)
            os.link(film, target)
    print(target)


if __name__ == "__main__":
    main()

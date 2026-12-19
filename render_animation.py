"""Run with Python 3.10+, Pillow, NumPy, FFmpeg and FFprobe. See Shot-list-v5.md."""

from pathlib import Path
import os, subprocess as sp, tempfile, sys, datetime, shutil

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
from camera_plan import shots, DURATION
from concurrent.futures import ThreadPoolExecutor

OUT = ROOT / "output"
OLD = OUT / "old"
OLD.mkdir(parents=True, exist_ok=True)
FPS = 24
cuts = [round(keys[0][0] * FPS) for name, keys in shots] + [round(FPS * DURATION)]
names = [k for k, _ in shots]


def ff(*args):
    return ["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)]


def verify(p, n):
    info = (
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,r_frame_rate",
                "-of",
                "csv=p=0",
                p,
            ]
        )
        .decode()
        .strip()
    )
    if info != f"1920,1080,24/1,{n}":
        raise ValueError((p, info, n))


def publish(tmp, p):
    if p.exists():
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        backup = OLD / f"{p.stem}-{stamp}{p.suffix}"
        try:
            os.link(p, backup)
        except OSError:
            shutil.copy2(p, backup)
    os.replace(tmp, p)


def soundtrack(tmp):
    wav = tmp / "mix.wav"
    sp.run(
        ff(
            "-i",
            "audio-final.m4a",
            "-i",
            "References/008-02-unplugged/pop.wav",
            "-filter_complex",
            "[0:a]atrim=duration=158.16,apad=whole_dur=160[s];[1:a]adelay=119725:all=1[fx];[s][fx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.99:level=0:latency=1",
            "-ar",
            48000,
            "-ac",
            2,
            "-c:a",
            "pcm_f32le",
            wav,
        ),
        check=True,
    )
    return wav


def scene(i, tmp, wav):
    import animation as a

    start, last = cuts[i : i + 2]
    name = names[i]
    path = tmp / (name + ".mp4")
    print("Rendering", name, flush=True)
    cmd = ff(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        24,
        "-i",
        "-",
        "-ss",
        start / FPS,
        "-t",
        (last - start) / FPS,
        "-i",
        wav,
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:v",
        "libx264",
        "-threads:v",
        4,
        "-crf",
        15,
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        path,
    )
    ctx = a.Stage(i)
    with sp.Popen(cmd, stdin=sp.PIPE) as p, ThreadPoolExecutor(3) as pool:
        for b in range(start, last, 12):
            for frame in pool.map(ctx.render, range(b, min(b + 12, last))):
                p.stdin.write(frame)
        p.stdin.close()
        if p.wait():
            raise RuntimeError(name)
    verify(path, last - start)
    publish(path, OUT / path.name)


def assemble(tmp, wav):
    listing = tmp / "edit.ffconcat"
    with listing.open("w") as f:
        for i, name in enumerate(names):
            src = OUT / (name + ".mp4")
            n = cuts[i + 1] - cuts[i]
            verify(src, n)
            print(f"file '{src}'\nduration {n / FPS:.9f}", file=f)
    dst = tmp / "Skynet-Animated.mp4"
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
            wav,
            "-i",
            "Lyrics.srt",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:s",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=eng",
            "-disposition:s:0",
            "0",
            "-movflags",
            "+faststart",
            dst,
        ),
        check=True,
    )
    verify(dst, cuts[-1])
    stamps = sp.check_output(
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
    ).decode()
    if any(
        abs(float(x) - i / FPS) > 0.0001
        for i, x in enumerate(sorted(map(float, stamps.split())))
    ):
        raise ValueError("Video presentation times do not match the 24 fps timeline")
    publish(dst, OUT / dst.name)


if __name__ == "__main__":
    args = sys.argv[1:]
    unknown = (
        set(args) - set(names) - {str(i + 1) for i in range(len(names))} - {"assemble"}
    )
    if unknown:
        raise SystemExit("Use a filename stem from References, e.g. 008-02-unplugged")
    if names[-2] in args or "14" in args:
        args.append(names[-1])
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        tmp = Path(td)
        wav = soundtrack(tmp)
        for i, name in enumerate(names):
            if not args or name in args or str(i + 1) in args:
                scene(i, tmp, wav)
        if not args or "assemble" in args:
            assemble(tmp, wav)

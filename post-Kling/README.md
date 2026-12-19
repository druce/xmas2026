# Post-Kling editing

Run these commands from the project root. The scripts share the original cut points in `camera_plan.py` and the FFmpeg helpers in `render_animation.py`. Paths passed to the commands are relative to the project root unless absolute.

## Assemble and verify

```sh
python3 post-Kling/film.py verify
python3 post-Kling/film.py build --output output/Skynet-Kling-Rebuilt.mp4
```

The first command checks the existing master. The second joins the 15 synchronized clips in `output/final/` without re-encoding, copies the continuous mix and subtitles from `output/Skynet-Kling-01-08.mp4`, and leaves captions off by default. It checks every frame against the individual clips, the audio stream against the mix, and all lyrics against `Lyrics.srt` before saving. Choose a fresh output path for each run. Use `--shots` and `--master` to point to other input locations.

## Recreate individual shots

```sh
python3 post-Kling/film.py render --retime 01 09.3 --output output/check-shots
```

This writes the opening, reprise and end card to a new folder. To substitute all recovered edits in a fresh master, run the following command.

```sh
python3 post-Kling/film.py build --retime 01 06 07.1 07.2 08.1 08.2 08.3 09.1 09.2 09.3 --output output/Skynet-Kling-Retimed.mp4
```

The frame maps and measurements apply to the approved takes. Keep the following media outside Git. The raw-take paths in the table are relative to `output/final/sources/` unless otherwise stated.

| Shot | Input | Timing and compositing |
| --- | --- | --- |
| 01 | `001.mp4` | Preserve the glints from frame 206 onward. Use the original title and fade. |
| 02–05 | Synchronized clips in `output/final/` | Reuse the approved edits. The original raw-to-sync scripts were unavailable. |
| 06 | `006-job-loss.mp4` | Stabilize the hands and boxes and match the bow to the vocal. |
| 07.1–07.2 | Project-root `K07.1.mp4`, `K07.2.mp4` and `audio-final.m4a` | Retime taps and kicks with `Kling-07/Kick-timing.csv` for the kick line. |
| 08.1–08.2 | The continuous mix movie above | Extract the already timed glide and plug shots. The earlier `retime_kling_08.py` and `retime_kling_01.py` create the intermediate edits. |
| 08.3 | `008-3-jump.mp4` | Match takeoff, apex and landing to the music. |
| 09.1 | `009-1.mp4` | Recreate the 82-frame interpolated walk, then apply the tracked push. |
| 09.2 | `009-2.mp4` | Preserve the lowered mask and reaction. |
| 09.3 and 10 | `009.3.mp4` and project-relative `output/final/old/before-009.3-retake/010-holiday-card.mp4` | Keep glint timing, stabilize the pullback and dissolve to the previous card. The hyphenated `009-3.mp4` is an earlier take. |

If the four synchronized clips for 02–05 need restoring, the following exports in `output/` match them byte for byte.

| Export | Name in the shots folder |
| --- | --- |
| Kling-02-Sync-Test.mp4 | 002-robot-salute.mp4 |
| Kling-03-Retake-Sync.mp4 | 003-memos.mp4 |
| Kling-04-Sync.mp4 | 004-bridge.mp4 |
| Kling-05-Sync.mp4 | 005-bears.mp4 |

## Code and dependencies

- `film.py` joins the clips, sets subtitle flags and verifies the result. `retime.py` handles decoding, temporary files and encoding.
- `scenes.py` and `dance.py` contain the approved frame maps and effects. `geometry.py` reads the six CSVs in `tracks/` and applies their camera and hand measurements.
- `tracking.py` provides measurement functions for new takes. `earlier.py` preserves earlier compositing recipes for comparison. Neither runs in the default build.
- The tested setup used Python 3.11, NumPy 2.3.5, SciPy 1.15.3, Pillow 12.0.0, FFmpeg and FFprobe 9.1. Use the project's macOS title fonts for shot 01. Allow several GB of scratch space for retiming. Different codecs, fonts or versions can change encoded bytes.

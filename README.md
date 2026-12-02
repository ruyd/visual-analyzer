# visual-analyzer

Offline pre-screen for footage and photos: **one line per clip**, full detail as JSON on disk, so an agent (or you)
can sort and reject clips without looking at contact sheets. Everything runs on this Mac. The analyzer reads
**local files only**; URLs go through the separate fetch helper `visual-fetch` first.

```bash
visual-analyze <file|dir|url> ...            # people, POV score, text, look, duplicates (CPU)
visual-analyze --ask --expect japan <dir>                 # + local VLM caption, place, WRONG-PLACE? flag (GPU)
```

Example line:

```
rzz-harbour-walk-sunset-bridge.mp4 | pov 0.75 (first-person among people) | people 4, body 8%, face 0.0% | text none |
dark 0% sat 0.25 luma 0.43 | in 4.42s | dup: none | bridge,water | VERTICAL WRONG-PLACE? (istanbul) | "A sunset view of …"
```

| Field | Meaning |
|---|---|
| `pov / impersonal / no-people` + score | traveler POV ("could a traveler with a phone have filmed this, as is?"): ≥0.5 = POV. SigLIP2 zero-shot; the shot type it matched in brackets. 21/25 on labelled clips; blind spots: a lone posed subject (ad vs cosplayer), night crowds at head height |
| `cam handheld 0.21` | camera from optical flow (videos): `handheld` (hand shake ≥0.15 % of width), `steady-handheld` (0.05–0.15), `smooth` (gimbal, drone, slider, vehicle), `static` (tripod, timelapse). Handheld + people in frame lifts POV to ≥0.6 |
| `polish 0.85 dof 3.1` | SigLIP "commercial shoot / hired model" vs "casual visitor video" (0–1) and subject-vs-background sharpness (shallow focus; info only) |
| `people N, body %, face %` | YOLOX-L person count (max over 3 frames), tallest body and largest face as % of the frame |
| `text ja / latin-only / none` | Apple Vision OCR script of on-screen text |
| `dark % sat luma` | share of dark samples, median saturation and brightness (12 samples) |
| `in Xs` | sharpest well-lit sample time: a suggested in-point |
| `dup:` | same clip `(=same)` or same shoot/place `(~0.27)` among clips in the same folder(s) / `--lib` |
| tags | Apple Vision scene labels |
| flags | `SOLO-KID?` `DARK` `DULL` `VERTICAL` `WRONG-PLACE? (city)` (`--ask --expect`) `NOT-JA-TEXT?` (`--expect japan`) `RULE-SAYS-POV` (people rule disagrees with SigLIP) `AD-LOOK` (polish ≥0.6 + one person + camera not handheld: hired-model ad, POV capped at 0.3) |
| `"caption"` | `--ask`: one-line VLM description |

Options: `--ask`, `--expect <region>`, `--lib DIR` (repeatable; `all` = whole cache) for duplicate checks,
`--no-persons`, `--no-siglip`, `--no-motion`, `--no-dups`, `--force` (ignore cache), `--json` (summary JSON per clip).

## URLs: `visual-fetch` (fetch.py)

`visual-analyze <url>` calls the fetcher, then analyses the local result. Standalone:
`visual-fetch <url>... [--full] [--out DIR] [--json]` prints `local-path  mode  url` (or `ERROR  reason`).
Files land in `~/.cache/visual-analyzer/fetch/<source>-<id>/` with a `source.json` (origin URL, mode, files).

| Input | Screening (default) | `--full` |
|---|---|---|
| Pexels video page | 3 storyboard previews (387 px, a frame-set folder); if they 404 (older videos) an 8 s cut from the middle of the CDN file via ffmpeg range reads (~1 MB; motion works; in-point reported on the original's clock) | whole file via `pexels.com/download/video/<id>/` |
| Pexels photo page | `images.pexels.com/photos/<id>/…?w=1920` | same |
| Unsplash | `images.unsplash.com/photo-…` links (w=4000, q=90, jpg). unsplash.com pages: 401 to scripts → error telling you to pass the image link | same |
| Pixabay | `cdn.pixabay.com/…` links. pixabay.com pages: Cloudflare → error telling you to pass the CDN link | same |
| Wikimedia Commons `File:` page | `Special:FilePath` redirect (rate-limited, ~1 file / 90 s) | same |
| Any direct media URL | downloaded as is | same |

No browser user-agent spoofing: requests identify as `visual-analyzer/1.0`.

## Speed

~4 s per new clip on an M2 Pro (all CPU engines incl. motion: 8 s of the clip at 320 px) + ~6 s model loading per run; `--ask` adds ~2.5 s/clip on the GPU.
Cached clips: 0.1 s (rule changes re-score cached clips instantly). 130 clips: ~9 min, `--ask` ~5.5 min more. `--ask` is skipped while an image-generation model
(mflux / Animagine scripts) runs: one GPU model at a time on 16 GB.

## Where things live

| What | Where | Size |
|---|---|---|
| Code | `~/sources/visual-analyzer/` (`analyze.py`, `engines/`) | — |
| Commands | `~/.local/bin/visual-analyze` → `analyze.py`, `~/.local/bin/visual-fetch` → `fetch.py` | — |
| Python env for the models | `~/.venvs/visual-analyzer` (uv, Python 3.12; `requirements.txt`) | 1.5 GB |
| Apple Vision probe | `engines/vision.swift`, compiled to `engines/vision` on first run (built into macOS, no model files) | — |
| YOLOX-L person detector | HF cache `~/.cache/huggingface/hub/models--yzd-v--DWPose/` (`yolox_l.onnx`; shared with DWPose pose work) | 207 MB |
| SigLIP2-base (POV) | HF cache `models--google--siglip2-base-patch16-224` | 1.4 GB |
| Qwen3-VL-2B-Instruct 4-bit (`--ask`) | HF cache `models--mlx-community--Qwen3-VL-2B-Instruct-4bit` | 1.7 GB |
| Fetched media | `~/.cache/visual-analyzer/fetch/<source>-<id>/` | previews ~50 KB, cuts ~1 MB |
| Results | `~/.cache/visual-analyzer/<name>-<pathhash>.json` (all frames, labels, OCR, boxes, prints, answers) | ~40 KB/clip |

All model licences: Apache-2.0 (YOLOX, SigLIP2, Qwen3-VL-2B); Apple Vision is an OS framework.

## Setup on a new Mac

```bash
uv venv ~/.venvs/visual-analyzer --python 3.12 && VIRTUAL_ENV=~/.venvs/visual-analyzer uv pip install -r requirements.txt
```

Models download on first use only if you fetch them: `huggingface_hub.snapshot_download` for
`yzd-v/DWPose` (`yolox_l.onnx`), `google/siglip2-base-patch16-224`, `mlx-community/Qwen3-VL-2B-Instruct-4bit`.
Missing engines are skipped (the line says less). Needs ffmpeg/ffprobe and Xcode command-line tools (swiftc).

Env overrides: `VISUAL_ANALYZER_PY` (python with the engines), `VISUAL_ANALYZER_CACHE`.

## Accuracy and research

`RESEARCH.md`: options compared (Apple Vision, YOLOX, CLIP-H, SigLIP2, small VLMs), measurements on 25 labelled clips
and 130 library clips, what each engine is good and bad at.

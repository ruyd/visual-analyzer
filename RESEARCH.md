# visual-analyzer: research and measurements (1 Dec 2026)

Built as `footqa` for @medialocity's first long-form video (`youtube-videos/medialocity/01-pokemon-regions`), moved
here the same day. Clip names below are that film's footage files; "our clips" = those.

Goal: stop paying tokens for contact sheets (~1–3k tokens each). A local tool looks at the footage and Claude reads one
line per clip. Tool: `visual-analyze <file|dir|pexels video URL>` (see README.md).

## Options (M2 Pro 16 GB)

| Engine | Installed? | Answers | Speed / RAM | Licence | Verdict |
|---|---|---|---|---|---|
| **Apple Vision** (Swift, `engines/vision.swift`) | built into macOS | OCR ja+en, faces, human boxes, ~1,300 scene labels (crowd, child, cityscape, kimono, statue…), aesthetics score, feature print (dups), saliency | **0.12 s/frame** (all requests), ~50 MB | OS framework | **Use.** OCR and labels are good. Its person boxes miss crowds (0 humans on Tokyo Station plaza) |
| **YOLOX-L person detector** (`yolox_l.onnx` from the DWPose cache, `engines/persons.py`) | yes (HF cache, `~/.venvs/visual-analyzer` onnxruntime) | person count + box size | 0.48 s/frame CPU, 550 MB | Apache-2.0 | **Use.** Counts crowds (15–21 people) that Vision misses |
| ffmpeg + numpy | yes | luma, saturation, sharpness → dark %, dull, best in-point, orientation | ~1 s/clip (12 seeks) | — | **Use** |
| CLIP ViT-H **image tower only** (h94 IP-Adapter encoder) | yes | embeddings: few-shot nearest neighbours, dups | 0.11 s/frame MPS, 2.9 GB, 3 s load | MIT (OpenCLIP) | Tested, **not used**: no text tower, so no prompts; kNN POV 17/25, worse than the rules. Vision feature print does the dups already |
| **SigLIP2-base** (`google/siglip2-base-patch16-224`, `engines/siglip.py`) | **yes since 1 Dec** (Ruy OK'd; 1.5 GB fp32 file in the HF cache) | zero-shot shot type from text prompts | CPU ~0.1 s/frame + 3 s load; 2.6 GB RAM | Apache-2.0 | **Use for POV: 21/25.** Useless for place (below) |
| SigLIP2 so400m, MobileCLIP2 | no | same, bigger | — | Apache / Apple | Not tried |
| **Qwen3-VL-2B-Instruct 4-bit** (mlx-community, `engines/vlm.py`, venv `~/.venvs/visual-analyzer`, mlx-vlm 0.8.2) | **yes since 1 Dec** (Ruy OK'd; 1.8 GB + 0.8 GB venv) | place name, "in Japan?", one-line caption | ~0.85 s/question/frame on GPU, 3.8 GB peak | Apache-2.0 | **Use for place (`--ask`)**: caught Boston, New York and an Istanbul clip, 0 false alarms in 130. Its POV yes/no says yes to almost everything: not used |
| SmolVLM2-2.2B, Moondream2 | no (mlx SmolVLM2 4.5 GB, Moondream2 3.9 GB) | one-line caption, yes/no ("Is this in Japan?", "Is the camera above the crowd?", "Is a child alone?") | est. 2–6 s/frame, 2–4 GB | Apache-2.0 | Second step, for finalists only. Uses the GPU, so one-model-at-a-time applies |
| Qwen2.5-VL 3B / 7B | no | best small-VLM accuracy, reads landmarks | 3B ok; 7B 4-bit ~5 GB, slow next to other jobs | 3B = Qwen research licence (non-commercial), 7B Apache | 3B licence is wrong for a monetized channel; 7B too heavy for routine use |
| Florence-2 (0.23/0.77 B) | no | captions, detection, OCR; weak at yes/no | fast | MIT | Overlaps with Vision; skip |
| MediaPipe face / imagehash | no (pip) | faces / pHash | fast | Apache / BSD | Not needed: Vision faces + feature print cover them |

## Measured on our clips (25 judged + 4 unclear, 3 frames each, labels = Ruy's verdicts + PRODUCTION.md rules)

| Check | Result |
|---|---|
| **Traveler-POV** (rule: bodies ≥25 % frame height, lone polished subject ×0.5, wide city ×0.5, crowd + small bodies ×0.6) | **18/25 (72 %)**, baseline "nothing is POV" = 64 %. Right: Shinsekai, temple stairs, takoyaki, temizu = pass; Shibuya, Tenmonkan, kimono ad = fail. **Wrong:** Dotonbori (r39-1, Ruy's fail) and Namba look like Shinsekai to it (street-level crowds with big bodies); band (people small in a wide shot), cosplay (lone posed subject = same signal as the kimono ad), taxi backseat (no people) and the Nara deer (deer is the subject). The POV call is semantic; counts alone can't make it |
| People facts | Reliable: counts 0–21 match the frames; max body % and face % sensible. Faces are small in most stock clips (≤1 %) |
| Solo kid | Gemini kid image flagged (right); kimono woman also flagged (Vision gives "child" 0.3, false alarm); teen with net (r6-1) missed. Treat as "check this" |
| On-screen text | Japanese OCR works (Dotonbori, Shinsekai, Shibuya, Tenmonkan read as `ja`). No `latin-only` text in our set |
| **Wrong place (Boston as Sapporo)** | **Not caught.** The Boston clip has no text and Vision labels it "cityscape, frozen, building", like Sapporo. Needs SigLIP2 prompts or a VLM |
| **Duplicates** (Vision feature print, 130 library files, ~15 min one-time, then cached) | **2 exact duplicates found in the film's footage folder**: r1-1 = r9-1 (Pexels 6799270) and r15-1 = rzz-concert-hall-empty (35122004), both distance 0.0. Same shoot/place at 0.22–0.38: r49-1 vs rzz-sapporo-snowy-street-night (Pexels 31150441/31150440), r68-1/r68-2 volcano smoke, Aso crater lake 1/2, Kikuchi gorge 1/2. Different videos start at ≥0.41 → threshold 0.40 |
| Look | Dark (concert hall 25 %), dull (Tokyo Station sat 0.11, Ushiku statue 0.05), vertical (Shibuya, Sapporo street, pagodas) all match the frames |

Speed: ~4–7 s per new clip (3 frames Vision + YOLOX, 12 look samples), 0.1 s cached. Pexels URLs: 3 of the 15
storyboard previews at 387 px (`images.pexels.com/videos/<id>/pictures/preview-N.jpeg`, no video download), so small
people count lower there.

## SigLIP2 test (1 Dec, after Ruy OK'd the download)

Generic prompts only (4 "traveler" prompts: people at eye level, a person's close-up, hands close-up, first-person among
people; 13 "impersonal" ones: aerial, skyline, crowd from above / from high up / from a distance, posed-model ad, empty
street/interior, landscape, insect, city timelapse, tourists far away, building). POV = softmax share on the traveler
prompts, median over 3 frames.

| | Result |
|---|---|
| POV, SigLIP2 alone | **21/25 (84 %)** vs 18/25 rules. Now right: Dotonbori r39-1 (0.17), Namba, Tokyo Station plaza, band (0.76), Nara deer (0.98), temple stairs, takoyaki, temizu |
| Still wrong | kimono ad (0.97 "POV"), Shinsekai (0.13, "distant crowd"; the rule said POV, so the tool flags `RULE-SAYS-POV`), cosplay (0.42 "posed model"), taxi backseat (0.38) |
| SigLIP + rule mix | no gain (0.7 weight: same 21/25; 0.5: 19/25), so SigLIP alone sets the score |
| Clip-specific prompts (leaky, not used) | 23/25: shows the ceiling, but it only memorises our test clips |
| **Wrong place** | **Fails.** "Japan vs US/Europe/China/Korea" prompts score every frame low on Japan (median 0.13); the Boston clip ranks 36th–61st of 130, below real Kobe, Minato Mirai and Aso shots. The base model doesn't know landmarks. Needs a VLM |
| Pexels preview (387 px) | the band scored 0.49 from previews vs 0.76 from the downloaded clip: treat 0.4–0.6 on URLs as "look" |

Run time after the one-decode fix: 130 library clips in 6.5 min (~3 s/clip incl. all models), 0.1 s cached.

## VLM test (1 Dec, after Ruy OK'd it)

Qwen3-VL-2B 4-bit (Apache) instead of SmolVLM2/Moondream2: the only small VLM within the ~2 GB quoted (mlx SmolVLM2 is
4.5 GB, Moondream2 3.9 GB). Middle frame of all 130 library clips, three questions, 5.5 min (GPU, 3.8 GB peak).

| Question | Result |
|---|---|
| "Was this filmed in Japan?" | "no" on 17/130. 14 of those are can't-tell shots (interiors, insects, AI images, airplane window, a rocket, a lone tree) with place "unknown": not flagged |
| "Which city or region?" + "no" | Test frames: 3 flags, all real: Boston (`rzz-sapporo-odori-park-evening`, the known bad clip), New York (r13-1, intended plate) and **Istanbul: `rzz-harbour-walk-sunset-bridge.mp4`** (Pexels 34583730, page gives no place; Golden Horn Metro Bridge with a mosque on the skyline, checked by eye). Final `--ask` run (a slightly different middle frame): Boston + Istanbul again, New York missed (place "unknown"), and **`rzz-band-park.mp4` = Mexico City** (golden-domed bandstand; plausibly the Kiosco Morisco, not verified). 0 flags on real Japan shots. Answers depend on the frame: a miss is not proof of Japan |
| One-line caption | Accurate and specific ("vendor places takoyaki on a hot grill", "high-angle view of a crowded intersection"); names landmarks it knows |
| "Could a tourist with a phone film this at eye level?" | Useless: yes on 26/29, including drone and aerial shots. Dropped |

## Motion + ad polish (1 Dec, no download)

**Motion** (`engines/motion.py`, OpenCV LK flow → similarity transform per frame, 8 s from the clip's middle at
320 px, ~1.6 s/clip): hand shake = RMS of the camera path minus its 0.5 s moving average, % of frame width.
On 91 library videos it sorts cleanly: drones, timelapses, tripod and gimbal shots < 0.03; every handheld POV pass
0.19–0.79 (Shinsekai 0.21, temple stairs 0.19, temizu 0.21, takoyaki 0.56, Nara deer 0.59, cosplay 0.79). Ruy's
Dotonbori fail is gimbal-smooth (0.026); the kimono ad 0.10. Phones stabilise, so "smooth" is not proof of a pro
rig, but "handheld" is strong traveler evidence. Rule: handheld + people in frame → POV ≥ 0.6.

**Ad polish:** SigLIP "commercial shoot / hired model / fashion shoot" vs "casual visitor video" gives kimono ad 0.90
and cosplay 0.92 (both polished: true), candid clips ≤ 0.1. Depth of field (Laplacian inside the biggest person box /
outside) gives kimono 2.8, cosplay 1.9, candid 0.4–1.6, but also fires on statues against the sky (Ushiku Daibutsu
2.7–13.9), so it is info only. What separates the ad from the cosplay is Ruy's own tell: unarranged life in frame and
a phone in hand. Rule: AD-LOOK = polish ≥ 0.6 + one person + camera not handheld → POV ≤ 0.3. Library: AD-LOOK on the
kimono ad only (130 clips).

| POV on the 25 judged clips | |
|---|---|
| people-count rules | 18/25 |
| SigLIP2 | 21/25 |
| **SigLIP2 + handheld + AD-LOOK** | **24/25**: only the taxi backseat stays wrong (0.38, smooth car ride, driver's back) |

Caveat: both rules were set on these same 25 clips and AD-LOOK rests on one confirmed ad. Re-check on the next
batch Ruy judges before trusting the 24/25.

## Recommendation

1. **Use `visual-analyze`** as the first pass: it costs ~40 tokens per clip instead of a contact sheet. Trust people
   counts, text script, dups, dark/dull/vertical. The POV score (SigLIP2) sorts well; eyeball only the top few per row.
2. **Done (1 Dec): SigLIP2-base sets the POV score** (21/25). Lone posed subjects (ad vs cosplayer) and
   night crowds at head height are its blind spots: eyeball those.
3. **Done (1 Dec): `--ask` runs Qwen3-VL-2B** on the middle frame: place, "in Japan?", a one-line caption, and a
   `WRONG-PLACE? (city)` flag when it says "no" AND names a non-Japan place. Run it on every new candidate batch
   (~2.5 s/clip, cached). The caption replaces most contact-sheet looks; still eyeball finalists for the POV feel.

Files: `analyze.py`, `engines/vision.swift` (+ compiled `vision`), `engines/persons.py`, `engines/siglip.py`, `engines/vlm.py`,
`~/.cache/visual-analyzer/<name>-<hash>.json` (all frames, labels, OCR, boxes, prints, look samples).

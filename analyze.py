#!/usr/bin/env python3
"""visual-analyzer: offline footage / photo pre-screen. ONE line per clip, full detail as JSON on disk.

  visual-analyze <file|dir|url> ... [--ask] [--expect japan] [--lib DIR ...] [--full] [--json] [--force]

Analyses LOCAL files only: videos, images, folders (a folder with a frames source.json from visual-fetch counts as
one clip). A URL argument is handed to visual-fetch (fetch.py) first, which returns local files (previews by default,
--full for whole videos); the analyzer never talks to a site itself.

Per clip: traveler-POV score (people at eye level vs crowds/aerials/skylines), people count / largest body / faces,
solo-kid flag, on-screen text script, dark %, saturation, luma, orientation, best in-point, near-duplicates,
scene tags; with --ask a local VLM adds a one-line caption + place (+ WRONG-PLACE? with --expect).
Everything runs locally (Apple Vision, YOLOX-L, SigLIP2-base, Qwen3-VL-2B). Models, speeds, accuracy: README.md,
RESEARCH.md. Cache: ~/.cache/visual-analyzer/ (one JSON per clip, keyed by name + path).
"""
import argparse, glob, hashlib, json, os, re, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
KIT = os.path.join(HERE, "engines")
CACHE = os.path.expanduser(os.environ.get("VISUAL_ANALYZER_CACHE", "~/.cache/visual-analyzer"))
VISION_SRC, VISION_BIN = os.path.join(KIT, "vision.swift"), os.path.join(KIT, "vision")
PERSONS = os.path.join(KIT, "persons.py")
SIGLIP = os.path.join(KIT, "siglip.py")
VLM = os.path.join(KIT, "vlm.py")
MOTION = os.path.join(KIT, "motion.py")
ENGINE_VERSION = 2   # bump when per-frame facts change: cached clips are re-analysed
PY = os.path.expanduser(os.environ.get("VISUAL_ANALYZER_PY", "~/.venvs/visual-analyzer/bin/python"))
HF = os.path.expanduser("~/.cache/huggingface/hub")
VLM_MODEL = os.path.join(HF, "models--mlx-community--Qwen3-VL-2B-Instruct-4bit")
# place names that count as "inside" an --expect region (lower case); anything else named = WRONG-PLACE?
REGIONS = {"japan": None}
JP_PLACES = re.compile(r"japan|tokyo|osaka|kyoto|nara|kobe|yokohama|sapporo|hokkaido|otaru|fukuoka|kyushu|kagoshima|"
                       r"kumamoto|aso|beppu|oita|nagoya|hiroshima|okinawa|sendai|nikko|hakone|fuji|kanto|kansai|shibuya|"
                       r"shinjuku|ginza|akihabara|asakusa|dotonbori|namba|machida|takachiho|miyazaki|yufuin|"
                       r"sakurajima|naruto|tokushima|shikoku|honshu|niigata|nagano|kanazawa", re.I)
REGIONS["japan"] = JP_PLACES
SIGLIP_MODEL = os.path.join(HF, "models--google--siglip2-base-patch16-224")
YOLOX_MODEL = os.path.join(HF, "models--yzd-v--DWPose")
VIDEO = (".mp4", ".mov", ".webm", ".m4v", ".mkv")
IMAGE = (".jpg", ".jpeg", ".png", ".webp", ".heic")
DUP_PRINT = 0.40   # Vision feature-print distance: 0 = same file/video, 0.2-0.38 = same place/shoot, >=0.41 different (calibrated on 130 stock clips)
JA = re.compile(r"[぀-ヿ一-鿿]")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=kw.pop("text", True), **kw)


def vision_bin():
    if not os.path.exists(VISION_BIN) or os.path.getmtime(VISION_BIN) < os.path.getmtime(VISION_SRC):
        r = sh(["swiftc", "-O", VISION_SRC, "-o", VISION_BIN])
        if r.returncode:
            sys.exit("visual-analyzer: swiftc failed: " + r.stderr[-400:])
    return VISION_BIN


def jsonl(cmd, paths):
    r = sh(cmd, input="\n".join(paths) + "\n")
    out = {}
    for l in r.stdout.splitlines():
        try:
            d = json.loads(l); out[d["path"]] = d
        except Exception:
            pass
    return out


def probe(path):
    r = sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height:stream_side_data=rotation:format=duration", "-of", "json", path])
    d = json.loads(r.stdout or "{}")
    st = (d.get("streams") or [{}])[0]
    w, h = st.get("width", 0), st.get("height", 0)
    rot = next((abs(int(s.get("rotation", 0))) for s in st.get("side_data_list", []) if "rotation" in s), 0)
    if rot in (90, 270):
        w, h = h, w
    return w, h, float(d.get("format", {}).get("duration", 0) or 0)


def one_pass(path, dur, tmp, n_look=12, k=3):
    """ONE decode of the clip (fast: stock clips often have a single keyframe, so seeks re-decode from 0):
    n_look 256 px frames for look stats + k analysis frames at <=1280 px. Very long clips fall back to seeks."""
    if dur > 120:
        return None
    r = sh(["ffmpeg", "-v", "error", "-y", "-i", path, "-filter_complex",
            f"[0:v]split=2[a][b];[a]fps={n_look / dur:.5f},scale=256:-2[l];[b]fps={k / dur:.5f},scale='min(1280,iw)':-2[f]",
            "-map", "[l]", os.path.join(tmp, "l%d.png"), "-map", "[f]", "-q:v", "3", os.path.join(tmp, "f%d.jpg")])
    L = sorted(glob.glob(os.path.join(tmp, "l*.png")), key=lambda x: int(re.findall(r"(\d+)", os.path.basename(x))[0]))
    F = sorted(glob.glob(os.path.join(tmp, "f*.jpg")), key=lambda x: int(re.findall(r"(\d+)", os.path.basename(x))[0]))
    if r.returncode or not L or not F:
        return None
    lt = [round(dur * (i + 0.5) / len(L), 2) for i in range(len(L))]
    ft = [round(dur * (i + 0.5) / len(F), 2) for i in range(len(F))]
    return list(zip(lt, L)), list(zip(ft, F))


def look_stats(path, dur, tmp, pre=None):
    """Luma, saturation, sharpness per sampled frame (pre = [(t, png)] from one_pass)."""
    from PIL import Image
    arr, ts = [], []
    if pre:
        for t, p in pre:
            arr.append(np.asarray(Image.open(p).convert("RGB"))); ts.append(t)
    elif dur == 0:
        im = Image.open(path).convert("RGB"); im.thumbnail((256, 256)); arr, ts = [np.asarray(im)], [0.0]
    else:
        n = 12
        for i in range(n):
            t = dur * (i + 0.5) / n; p = os.path.join(tmp, f"s{i}.png")
            if grab(path, t, p, "scale=256:-2"):
                arr.append(np.asarray(Image.open(p).convert("RGB"))); ts.append(round(t, 2))
    frames = []
    for i, a in enumerate(arr):
        f = a.astype(np.float32) / 255
        mx, mn = f.max(2), f.min(2)
        sat = float(np.mean(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)))
        g = f @ [0.299, 0.587, 0.114]
        lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        frames.append({"t": ts[i], "luma": round(float(g.mean()), 3), "sat": round(sat, 3),
                       "sharp": round(float(lap.var() * 1000), 3)})
    return frames


def grab(path, t, out, vf):
    """One frame near t. Keyframe-only decode first (~0.1 s on 4K), exact seek as fallback."""
    for pre in (["-skip_frame", "nokey"], []):
        sh(["ffmpeg", "-v", "error", "-y", *pre, "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1", "-vf", vf,
            "-q:v", "3", out])
        if os.path.exists(out) and os.path.getsize(out) > 0:
            return True
    return False


def extract(path, dur, tmp, k=3):
    """k analysis frames (25/50/75 %) at <=1280 px."""
    if dur == 0:
        return [(0.0, path)]
    out = []
    for i in range(1, k + 1):
        t = dur * i / (k + 1); p = os.path.join(tmp, f"f{i}.jpg")
        if grab(path, t, p, "scale='min(1280,iw)':-2"):
            out.append((round(t, 2), p))
    return out


def frame_facts(v, p):
    """Facts for one analysed frame from Vision (v) and YOLOX (p)."""
    W, H = v.get("w") or (p or {}).get("w", 1), v.get("h") or (p or {}).get("h", 1)
    labels = {a: round(b, 2) for a, b in v.get("labels", [])}
    if p is not None:
        hs = sorted(((b["b"][3] - b["b"][1]) / H for b in p.get("persons", [])), reverse=True)
    else:
        hs = sorted((b["b"][3] for b in v.get("humans", [])), reverse=True)
    faces = sorted((f["b"][2] * f["b"][3] for f in v.get("faces", [])), reverse=True)
    big = None
    if p is not None and p.get("persons"):
        big = max(p["persons"], key=lambda d: d["b"][3] - d["b"][1])["b"]
    text = " ".join(t["s"] for t in v.get("text", []) if t.get("c", 0) >= 0.3)
    return {"persons": len(hs), "big": sum(x >= 0.25 for x in hs), "max_body": round(hs[0], 3) if hs else 0,
            "faces": len(faces), "max_face": round(faces[0], 4) if faces else 0, "labels": labels,
            "text": text[:200], "ja_chars": len(JA.findall(text)),
            "latin_words": len(re.findall(r"[A-Za-z]{3,}", text)), "aesthetic": v.get("aesthetic"),
            "print": v.get("print"), "big_box": big}


def dof_ratio(img_path, box):
    """Sharpness inside the biggest person box / outside it (>~1.8 = shallow depth of field, a lens look)."""
    from PIL import Image
    if not box:
        return None
    g = np.asarray(Image.open(img_path).convert("L"), np.float32)
    lap = np.abs(g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    x1, y1, x2, y2 = [int(max(0, c)) - 1 for c in box]
    m = np.zeros(lap.shape, bool); m[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
    if m.sum() < 500 or (~m).sum() < 500:
        return None
    return round(float(lap[m].mean() / (lap[~m].mean() + 1e-3)), 2)


def pov_score(F):
    """Heuristic traveler-POV score 0..1 (median over frames). See RESEARCH.md."""
    n = np.median([f["persons"] for f in F]); big = np.median([f["big"] for f in F])
    maxh = np.median([f["max_body"] for f in F])
    crowd = np.median([f["labels"].get("crowd", 0) for f in F])
    wide = np.median([max(f["labels"].get(k, 0) for k in ("cityscape", "skyscraper", "aerial", "skyline"))
                      for f in F])
    if n == 0:
        return 0.0, "no people"
    s = min(1, big / 3) * 0.6 + min(1, maxh / 0.6) * 0.4
    why = f"{int(big)} big bodies"
    if n <= 1 and maxh > 0.6:
        s *= 0.5; why = "lone subject (ad / solo?)"
    if wide > 0.3:
        s *= 0.5; why += ", wide city"
    if crowd > 0.5 and maxh < 0.35:
        s *= 0.6; why += ", crowd"
    return round(float(s), 2), why


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def summarize(rec):
    F = rec["frames"]
    pov, why = pov_score(F) if F else (0.0, "no frames")
    pov_rule = pov
    sig = [f for f in F if "sig_pov" in f]
    if sig:  # SigLIP2 zero-shot: 21/25 vs 18/25 for the people-count rule
        pov = round(float(np.median([f["sig_pov"] for f in sig])), 2)
        shots = [f["sig_shot"] for f in sig]; why = max(set(shots), key=shots.count)
    mo = rec.get("motion") or {}
    jit = mo.get("jitter")
    cam = None
    if jit is not None:
        cam = ("handheld" if jit >= 0.15 else "steady-handheld" if jit >= 0.05 else
               "static" if mo.get("speed", 0) < 0.3 else "smooth")
    med_persons = np.median([f["persons"] for f in F]) if F else 0
    ads = [f["sig_ad"] for f in F if f.get("sig_ad") is not None]
    dofs = [f["dof"] for f in F if f.get("dof")]
    ad = round(float(np.median(ads)), 2) if ads else None
    dof = round(float(np.median(dofs)), 2) if dofs else None
    polished = ad is not None and ad >= 0.6   # dof alone fires on statues against the sky: info only
    ad_look = bool(polished and 1 <= med_persons <= 1 and (jit is None or jit < 0.15))
    if cam == "handheld" and med_persons >= 1 and not ad_look and pov < 0.6:
        pov, why = 0.6, "handheld among people"     # phone in hand + people in frame: traveler evidence
    if ad_look:
        pov, why = min(pov, 0.3), "ad look: polished lone subject, steady camera"
    persons = int(max(f["persons"] for f in F)) if F else 0
    maxb = max((f["max_body"] for f in F), default=0); maxf = max((f["max_face"] for f in F), default=0)
    kids = [(f["labels"].get("child", 0) + f["labels"].get("teen", 0) * 0.5, f["labels"].get("adult", 0)) for f in F]
    kid = max((k for k, _ in kids), default=0)
    solo_kid = any(k >= 0.25 and k >= a for k, a in kids) and np.median([f["persons"] for f in F]) <= 1
    ja = sum(f["ja_chars"] for f in F); lat = sum(f["latin_words"] for f in F)
    script = "ja" if ja >= 2 else ("latin-only" if lat >= 3 else "none")
    L = rec["look"]
    dark = round(100 * np.mean([x["luma"] < 0.10 for x in L])) if L else 0
    sat = round(float(np.median([x["sat"] for x in L])), 2) if L else 0
    luma = round(float(np.median([x["luma"] for x in L])), 2) if L else 0
    ok = [x for x in L if x["luma"] >= 0.15] or L
    best = max(ok, key=lambda x: x["sharp"])["t"] if ok and rec["dur"] else None
    if best is not None and rec.get("clip_start"):  # a cut from a longer video: in-point on the original's clock
        best = round(best + rec["clip_start"], 2)
    tags = {}
    for f in F:
        for k, c in f["labels"].items():
            if k not in ("outdoor", "structure", "people", "adult", "sky", "land", "material"):
                tags[k] = tags.get(k, 0) + c
    rec["summary"] = {"pov": pov, "pov_why": why, "pov_rule": pov_rule, "cam": cam, "jitter": jit,
                      "cam_speed": mo.get("speed"), "fps": mo.get("fps"), "ad": ad, "dof": dof, "ad_look": ad_look, "persons": persons, "max_body": maxb, "max_face": maxf,
                      "solo_kid": bool(solo_kid), "child_score": round(kid, 2), "script": script, "dark_pct": dark,
                      "sat": sat, "luma": luma, "orient": rec["orient"], "best_in": best,
                      "tags": [k for k, _ in sorted(tags.items(), key=lambda x: -x[1])[:4]]}
    return rec


def line(rec):
    s = rec["summary"]
    flags = []
    if s["solo_kid"]: flags.append("SOLO-KID?")
    if s["script"] == "latin-only" and s.get("expect") == "japan": flags.append("NOT-JA-TEXT?")
    if s["dark_pct"] >= 25: flags.append("DARK")
    if s["sat"] < 0.15: flags.append("DULL")
    if s["orient"] != "landscape": flags.append(s["orient"].upper())
    if s.get("wrong_place"): flags.append(f"WRONG-PLACE? ({s['place']})")
    if s.get("ad_look"): flags.append("AD-LOOK")
    dup = ",".join(d["name"] + ("(=same)" if d["dist"] < 0.05 else f"(~{d['dist']:.2f})") for d in rec.get("dups", [])) or "none"
    pov = "pov" if s["pov"] >= 0.5 else ("impersonal" if s["persons"] else "no-people")
    if s["pov"] < 0.5 and s.get("pov_rule", 0) >= 0.5:
        flags.append("RULE-SAYS-POV")
    return (f"{rec['name'][:44]} | {pov} {s['pov']:.2f} ({s['pov_why']}) | people {s['persons']}, body {s['max_body']*100:.0f}%,"
            f" face {s['max_face']*100:.1f}%"
            + (f" | cam {s['cam']} {s['jitter']:.2f}" if s.get("cam") else "")
            + (f" | polish {s['ad']:.2f}" + (f" dof {s['dof']:.1f}" if s.get('dof') else "") if s.get("ad") is not None else "")
            + f" | text {s['script']} | dark {s['dark_pct']}% sat {s['sat']} luma {s['luma']}"
            + (f" | in {s['best_in']}s" if s["best_in"] is not None else "")
            + f" | dup: {dup} | {','.join(s['tags'])}" + (" | " + " ".join(flags) if flags else "")
            + (f" | \"{s['caption'][:90]}\"" if s.get("caption") else ""))


def gpu_busy():
    r = sh(["pgrep", "-f", "mflux-generate|anime-models/gen.py|gen_t2i|gen_long2"])
    return bool(r.stdout.strip())


def ask_vlm(recs, args):
    """Qwen3-VL-2B on the middle frame of each clip without an answer yet: place, 'in <expect>?', caption."""
    exp = (args.expect or "").lower()
    todo = [r for r in recs if "vlm" not in r or r["vlm"].get("expect", "japan" if "japan" in r["vlm"] else "") != exp]
    if not todo:
        return
    if not (os.path.exists(PY) and os.path.isdir(VLM_MODEL)):
        print("visual-analyzer: --ask needs the venv + Qwen3-VL-2B (see README.md setup)", file=sys.stderr); return
    if gpu_busy():
        print("visual-analyzer: an image model is running (one GPU model at a time): skipping --ask", file=sys.stderr); return
    with tempfile.TemporaryDirectory() as tmp:
        mid = {}
        for i, r in enumerate(todo):
            p = os.path.join(tmp, f"m{i}.jpg")
            if r["kind"] == "video" and grab(r["source"], r["dur"] / 2, p, "scale='min(1280,iw)':-2"):
                mid[p] = r
            elif r["kind"] == "image":
                mid[r["source"]] = r
            elif r["kind"] == "frames":
                imgs = frame_files(r["source"])
                if imgs:
                    mid[imgs[len(imgs) // 2]] = r
        A = jsonl([PY, "-I", VLM] + ([f"--expect={args.expect}"] if args.expect else []), list(mid))
        for p, r in mid.items():
            a = A.get(p)
            if not a or "error" in a:
                continue
            place = re.sub(r"[.\s]+$", "", a.get("place", "")).strip()
            known = place and place.lower() != "unknown"
            inside = a.get("expect_yes")
            r["vlm"] = {"place": place, "expect": exp, "inside": inside, "caption": a.get("caption", "")}
            r["summary"]["place"] = place if known else None
            r["summary"]["caption"] = a.get("caption", "")
            r["summary"]["expect"] = exp or None
            rx = REGIONS.get(exp) or (re.compile(re.escape(exp), re.I) if exp else None)
            r["summary"]["wrong_place"] = bool(exp and known and inside is False and not rx.search(place))
            json.dump(r, open(cache_path(r["name"], r["source"]), "w"))


def frame_files(d):
    """Images of a frame-set folder (visual-fetch previews), in order."""
    try:
        meta = json.load(open(os.path.join(d, "source.json")))
        return [os.path.join(d, f) for f in meta.get("files", []) if os.path.exists(os.path.join(d, f))]
    except Exception:
        return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMAGE))


def is_frameset(d):
    try:
        return json.load(open(os.path.join(d, "source.json"))).get("kind") == "frames"
    except Exception:
        return False


def cache_path(name, src):
    h = hashlib.sha1(os.path.abspath(src).encode()).hexdigest()[:8]
    return os.path.join(CACHE, re.sub(r"[^\w.@-]", "_", name)[:100] + f"-{h}.json")


def cached(item, args):
    name, src, kind = item
    stamp = os.path.join(src, "source.json") if kind == "frames" else src
    key = f"{os.path.abspath(src)}:{os.path.getsize(stamp)}:{int(os.path.getmtime(stamp))}"
    cp = cache_path(name, src)
    if not args.force and os.path.exists(cp):
        rec = json.load(open(cp))
        if rec.get("key") == key and rec.get("engine_version") == ENGINE_VERSION \
                and (rec.get("motion") is not None or kind != "video" or args.no_motion) \
                and rec.get("persons_engine") == (not args.no_persons and os.path.isdir(YOLOX_MODEL) and os.path.exists(PY)) \
                and rec.get("siglip", False) == (not args.no_siglip and os.path.isdir(SIGLIP_MODEL) and os.path.exists(PY)):
            return key, rec
    return key, None


def analyse_all(items, args):
    """items = [(name, source, kind)] -> records. Cached ones are reused; each model loads ONCE per run."""
    out, todo = {}, []
    for it in items:
        key, rec = cached(it, args)
        if rec:  # re-score from the stored facts, so rule changes apply without re-analysis
            keep = {k: rec["summary"][k] for k in ("place", "caption", "expect", "wrong_place") if k in rec["summary"]}
            summarize(rec); rec["summary"].update(keep)
            out[it[0]] = rec
        else: todo.append((it, key))
    if not todo:
        return [out[it[0]] for it in items]
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp0:
        jobs = []
        for n, ((name, src, kind), key) in enumerate(todo):
            tmp = os.path.join(tmp0, str(n)); os.makedirs(tmp)
            try:
                if kind == "frames":
                    imgs = frame_files(src)
                    if not imgs:
                        raise ValueError("empty frame folder")
                    frames = [(float(i), p) for i, p in enumerate(imgs)]; dur = 0
                    w, h = Image.open(imgs[0]).size
                    look = [{**look_stats(p, 0, tmp)[0], "t": t} for t, p in frames]
                elif kind == "video":
                    w, h, dur = probe(src); op = one_pass(src, dur, tmp)
                    if op:
                        look = look_stats(src, dur, tmp, op[0]); frames = op[1]
                    else:
                        frames = extract(src, dur, tmp); look = look_stats(src, dur, tmp)
                else:
                    w, h = Image.open(src).size; dur = 0; frames = [(0.0, src)]; look = look_stats(src, 0, tmp)
            except Exception as e:
                print(f"visual-analyzer: skip {name}: {e}", file=sys.stderr); continue
            jobs.append((name, src, kind, key, w, h, dur, frames, look))
        paths = [p for j in jobs for _, p in j[7]]
        V = jsonl([vision_bin(), "--print"], paths)
        P = (jsonl([PY, "-I", PERSONS], paths)
             if not args.no_persons and os.path.exists(PY) and os.path.isdir(YOLOX_MODEL) else None)
        G = (jsonl([PY, "-I", SIGLIP], paths)
             if not args.no_siglip and os.path.exists(PY) and os.path.isdir(SIGLIP_MODEL) else None)
        vids = [j[1] for j in jobs if j[2] == "video"]
        MO = jsonl([PY, "-I", MOTION], vids) if vids and os.path.exists(PY) and not args.no_motion else {}
        os.makedirs(CACHE, exist_ok=True)
        for name, src, kind, key, w, h, dur, frames, look in jobs:
            F = []
            for t, p in frames:
                f = frame_facts(V.get(p, {}), (P or {}).get(p) if P is not None else None); f["t"] = t
                if G is not None and "pov" in G.get(p, {}):
                    f["sig_pov"], f["sig_shot"], f["sig_ad"] = G[p]["pov"], G[p]["shot"], G[p].get("ad")
                try:
                    f["dof"] = dof_ratio(p, f.get("big_box"))
                except Exception:
                    f["dof"] = None
                F.append(f)
            orient = "landscape" if w > h * 1.1 else ("vertical" if h > w * 1.1 else "square")
            side = {}
            try:  # sidecar from visual-fetch next to a fetched file (origin URL, clip offset)
                side = json.load(open(os.path.join(os.path.dirname(src), "source.json"))) if kind != "frames" else \
                    json.load(open(os.path.join(src, "source.json")))
            except Exception:
                pass
            rec = {"origin": side.get("url"), "clip_start": side.get("clip_start"),"name": name, "source": src, "key": key, "kind": kind, "w": w, "h": h, "dur": round(dur, 2),
                   "orient": orient, "persons_engine": P is not None, "siglip": G is not None, "frames": F,
                   "look": look, "engine_version": ENGINE_VERSION,
                   "motion": {k: v for k, v in MO.get(src, {}).items() if k != "path"} or None}
            summarize(rec)
            try:  # keep earlier VLM answers (place, caption) across re-analysis of the same file
                old = json.load(open(cache_path(name, src)))
                if old.get("key") == key and old.get("vlm"):
                    rec["vlm"] = old["vlm"]
                    for k in ("place", "caption", "expect", "wrong_place"):
                        if k in old.get("summary", {}):
                            rec["summary"][k] = old["summary"][k]
            except Exception:
                pass
            json.dump(rec, open(cache_path(name, src), "w"))
            out[name] = rec
    return [out[it[0]] for it in items if it[0] in out]


def collect(targets, full=False):
    """Local items (name, abs path, kind). URLs are fetched to local files by fetch.py first."""
    items = []
    for t in targets:
        if re.match(r"https?://", t):
            sys.path.insert(0, HERE)
            import fetch as fetcher
            try:
                d, meta = fetcher.fetch(t, full)
            except fetcher.FetchError as e:
                print(f"visual-analyzer: can't fetch {t}: {e}", file=sys.stderr); continue
            name = os.path.basename(d)
            if meta["kind"] == "frames":
                items.append((name, os.path.abspath(d), "frames"))
            else:
                f = os.path.join(d, meta["files"][0])
                items.append((name + os.path.splitext(f)[1], os.path.abspath(f), meta["kind"]))
        elif os.path.isdir(t) and is_frameset(t):
            items.append((os.path.basename(os.path.abspath(t)), os.path.abspath(t), "frames"))
        elif os.path.isdir(t):
            for f in sorted(os.listdir(t)):
                if f.lower().endswith(VIDEO + IMAGE) and not f.startswith("."):
                    p = os.path.abspath(os.path.join(t, f))
                    items.append((f, p, "video" if f.lower().endswith(VIDEO) else "image"))
        elif os.path.exists(t):
            items.append((os.path.basename(t), os.path.abspath(t), "video" if t.lower().endswith(VIDEO) else "image"))
        else:
            print(f"visual-analyzer: missing {t}", file=sys.stderr)
    return items


def find_dups(rec, library):
    out = []
    mine = [f["print"] for f in rec["frames"] if f.get("print")]
    for other in library:
        if other["name"] == rec["name"] or other["source"] == rec["source"]:
            continue
        theirs = [f["print"] for f in other["frames"] if f.get("print")]
        if not mine or not theirs:
            continue
        d = min(dist(a, b) for a in mine for b in theirs)
        if d < DUP_PRINT:
            out.append({"name": other["name"], "dist": round(d, 3)})
    return sorted(out, key=lambda x: x["dist"])[:3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="+")
    ap.add_argument("--no-persons", action="store_true", help="skip YOLOX (faster, weaker people counts)")
    ap.add_argument("--lib", action="append", default=[], help="extra folder(s) whose analysed clips are checked "
                    "for duplicates (target folders always are); 'all' = every clip in the cache")
    ap.add_argument("--no-siglip", action="store_true", help="POV from the people-count rule only (no SigLIP2)")
    ap.add_argument("--no-motion", action="store_true", help="skip camera-motion analysis (videos)")
    ap.add_argument("--no-dups", action="store_true")
    ap.add_argument("--ask", action="store_true", help="also ask the local VLM (Qwen3-VL-2B, GPU, ~2.5 s/clip): "
                    "one-line caption + place. Cached per clip.")
    ap.add_argument("--expect", help="with --ask: region the footage must be from (e.g. japan) -> WRONG-PLACE? flag")
    ap.add_argument("--full", action="store_true", help="URLs: download whole videos (default: previews / 8 s cut)")
    ap.add_argument("--force", action="store_true", help="ignore cache")
    ap.add_argument("--json", action="store_true", help="print the summary JSON instead of the line")
    args = ap.parse_args()
    recs = analyse_all(collect(args.targets, args.full), args)
    if args.ask:
        ask_vlm(recs, args)
    for r in recs:
        r["summary"]["expect"] = (args.expect or "").lower() or r["summary"].get("expect")
    if not args.no_dups:
        lib = {r["source"]: r for r in recs}
        dirs = {os.path.abspath(t) for t in args.targets if os.path.isdir(t)}
        dirs |= {os.path.abspath(os.path.dirname(r["source"])) for r in recs if r["kind"] != "frames"}
        dirs |= {os.path.abspath(d) for d in args.lib if d != "all"}
        for cp in glob.glob(os.path.join(CACHE, "*.json")):
            try:
                o = json.load(open(cp))
            except Exception:
                continue
            if o.get("source") in lib:
                continue
            if "all" in args.lib or (o.get("kind") in ("video", "image") and os.path.dirname(os.path.abspath(o["source"])) in dirs):
                lib[o["source"]] = o
        for r in recs:
            r["dups"] = find_dups(r, lib.values())
            json.dump(r, open(cache_path(r["name"], r["source"]), "w"))
    for r in recs:
        print(json.dumps({"name": r["name"], **r["summary"], "dups": r.get("dups", [])}) if args.json else line(r))
    print(f"visual-analyzer: {len(recs)} clips, detail in {CACHE}/", file=sys.stderr)


if __name__ == "__main__":
    main()

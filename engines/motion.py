"""Camera motion per clip (OpenCV, CPU, no model). JSON line per video path.
Run with ~/.venvs/visual-analyzer/bin/python -I. Reads up to 8 s from the middle of the clip at 320 px, every frame.

Per frame pair: sparse optical flow (Shi-Tomasi + pyramidal LK) -> similarity transform (RANSAC) = camera move.
Camera path = cumulative dx, dy, angle, log-scale. Split into a smooth part (0.5 s moving average) and jitter
(path - smooth). Also: subject motion (flow of RANSAC outliers), frame-to-frame change, fps, duration.
  speed  = smooth camera speed, % of frame width per second
  jitter = RMS hand shake, % of width (phone handheld ~0.1-0.5, gimbal/drone/tripod < ~0.05)
  zoom   = smooth zoom speed, %/s;   rot = rotation jitter, degrees
  local  = median subject-flow outside the camera move, % width per frame (timelapse crowds jump)
  change = mean abs grey difference between frames (0-1), cut = frames with a hard cut
"""
import sys, json, subprocess
import numpy as np, cv2

W = 320


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,avg_frame_rate:format=duration", "-of", "json", p],
                       capture_output=True, text=True)
    d = json.loads(r.stdout or "{}"); st = (d.get("streams") or [{}])[0]
    num, den = (st.get("avg_frame_rate") or st.get("r_frame_rate") or "30/1").split("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    return st.get("width", 0), st.get("height", 0), fps, float(d.get("format", {}).get("duration", 0) or 0)


def frames(p, w, h, dur, secs=8.0):
    H = int(round(W * h / w / 2) * 2) if w else 180
    start = max(0.0, dur / 2 - secs / 2)
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{secs:.2f}", "-i", p, "-vf",
                        f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
    a = np.frombuffer(r.stdout, np.uint8)
    n = len(a) // (W * H)
    return a[:n * W * H].reshape(n, H, W)


def smooth(x, k):
    if len(x) < 3:
        return x
    k = max(3, min(k | 1, len(x) // 2 * 2 - 1))
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def analyse(p):
    w, h, fps, dur = probe(p)
    F = frames(p, w, h, dur)
    if len(F) < 4:
        return {"path": p, "error": "too few frames"}
    dx, dy, da, ds, loc, chg, cuts = [], [], [], [], [], [], 0
    prev = F[0]
    for cur in F[1:]:
        c = float(np.mean(np.abs(cur.astype(np.int16) - prev.astype(np.int16)))) / 255
        chg.append(c)
        pts = cv2.goodFeaturesToTrack(prev, 300, 0.01, 6)
        m = None
        if pts is not None and len(pts) >= 8:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
            ok = st.ravel() == 1
            a, b = pts[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)
            if len(a) >= 8:
                m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5)
                if m is not None:
                    pred = a @ m[:, :2].T + m[:, 2]
                    res = np.linalg.norm(b - pred, axis=1)
                    out = res[inl.ravel() == 0]
                    loc.append(float(np.median(out)) / W * 100 if len(out) >= 5 else 0.0)
        if c > 0.25 or m is None:  # hard cut or no tracking: don't count as camera motion
            cuts += c > 0.25
            dx.append(0.0); dy.append(0.0); da.append(0.0); ds.append(0.0)
        else:
            s = float(np.hypot(m[0, 0], m[1, 0]))
            dx.append(float(m[0, 2])); dy.append(float(m[1, 2]))
            da.append(float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))); ds.append(float(np.log(max(s, 1e-6))))
        prev = cur
    k = int(round(fps / 2)) | 1
    out = {}
    path = {n: np.cumsum(v) for n, v in (("x", dx), ("y", dy), ("a", da), ("s", ds))}
    sm = {n: smooth(v, k) for n, v in path.items()}
    jit = {n: path[n] - sm[n] for n in path}
    vel = {n: np.diff(sm[n]) * fps for n in path}
    out["speed"] = round(float(np.median(np.hypot(vel["x"], vel["y"]))) / W * 100, 2)        # % width / s
    out["jitter"] = round(float(np.sqrt(np.mean(jit["x"] ** 2 + jit["y"] ** 2))) / W * 100, 3)  # % width
    out["rot"] = round(float(np.sqrt(np.mean(jit["a"] ** 2))), 3)
    out["zoom"] = round(float(np.median(np.abs(vel["s"]))) * 100, 2)
    out["local"] = round(float(np.median(loc)) if loc else 0.0, 3)
    out["change"] = round(float(np.median(chg)), 4)
    out["change_p90"] = round(float(np.percentile(chg, 90)), 4)
    out.update({"path": p, "fps": round(fps, 2), "dur": round(dur, 2), "frames": len(F), "cuts": cuts})
    return out


def main():
    paths = sys.argv[1:] or [l.strip() for l in sys.stdin if l.strip()]
    for p in paths:
        try:
            print(json.dumps(analyse(p)), flush=True)
        except Exception as e:
            print(json.dumps({"path": p, "error": str(e)[:200]}), flush=True)


if __name__ == "__main__":
    main()

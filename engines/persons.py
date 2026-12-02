"""YOLOX-L person detector (DWPose's yolox_l.onnx, already in the HF cache). JSON line per image.
Run with ~/.venvs/visual-analyzer/bin/python (onnxruntime + cv2). CPU only, ~0.3-0.5 s/frame."""
import sys, json, glob, os
import numpy as np, cv2, onnxruntime as ort

MODEL = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--yzd-v--DWPose/snapshots/*/yolox_l.onnx"))[0]

def nms(b, s, thr=0.45):
    x1, y1, x2, y2 = b.T; area = (x2-x1)*(y2-y1); order = s.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2-xx1, 0, None)*np.clip(yy2-yy1, 0, None)
        order = order[1:][inter/(area[i]+area[order[1:]]-inter) < thr]
    return keep

def main():
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name; S = 640
    grids, strides = [], []
    for st in (8, 16, 32):
        n = S//st; yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2)); strides.append(np.full((n*n, 1), st))
    grids = np.concatenate(grids); strides = np.concatenate(strides)
    paths = sys.argv[1:] or [l.strip() for l in sys.stdin if l.strip()]
    for p in paths:
        img = cv2.imread(p)
        if img is None: print(json.dumps({"path": p, "error": "unreadable"})); continue
        h, w = img.shape[:2]; r = min(S/h, S/w)
        pad = np.full((S, S, 3), 114, np.uint8); pad[:int(h*r), :int(w*r)] = cv2.resize(img, (int(w*r), int(h*r)))
        x = pad.transpose(2, 0, 1)[None].astype(np.float32)
        o = sess.run(None, {inp: x})[0][0]
        xy = (o[:, :2]+grids)*strides; wh = np.exp(o[:, 2:4])*strides
        score = o[:, 4]*o[:, 5]  # objectness * person class
        m = score > 0.3; xy, wh, score = xy[m], wh[m], score[m]
        b = np.concatenate([xy-wh/2, xy+wh/2], 1)/r
        k = nms(b, score) if len(score) else []
        dets = [{"b": [round(float(v), 1) for v in b[i]], "c": round(float(score[i]), 3)} for i in k]
        print(json.dumps({"path": p, "w": w, "h": h, "persons": dets}), flush=True)

if __name__ == "__main__":
    main()

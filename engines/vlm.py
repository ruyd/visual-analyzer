"""Qwen3-VL-2B (mlx-community/Qwen3-VL-2B-Instruct-4bit, Apache-2.0, HF cache) questions per image. JSON line per image.
Run with ~/.venvs/visual-analyzer/bin/python -I [--expect=<region>] [--q=place,caption]. GPU (MLX): analyze.py
checks the image-model lock first.
For finalists only (~2-4 s per question per frame). Questions are generic; don't add ones describing a test clip."""
import sys, os, glob, json, re, tempfile

QUESTIONS = {
    "place": "Which city or region is this? Answer with the place name only, or 'unknown'.",
    "caption": "Describe this shot in one short sentence.",
}


def main():
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image
    M = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--mlx-community--Qwen3-VL-2B-Instruct-4bit/snapshots/*"))[0]
    model, proc = load(M)
    args = sys.argv[1:]
    qs = list(QUESTIONS)
    while args and args[0].startswith("--"):
        a = args.pop(0)
        if a.startswith("--q="):
            qs = a[4:].split(",")
        elif a.startswith("--expect="):
            QUESTIONS["expect"] = f"Was this filmed in {a[9:].strip().title()}? Answer yes or no."
            qs.insert(1, "expect")
    paths = args or [l.strip() for l in sys.stdin if l.strip()]
    tmp = tempfile.mkdtemp()
    for p in paths:
        out = {"path": p}
        try:
            im = Image.open(p).convert("RGB"); im.thumbnail((768, 768))
            small = os.path.join(tmp, "q.jpg"); im.save(small, quality=90)
        except Exception:
            print(json.dumps({"path": p, "error": "unreadable"}), flush=True); continue
        for q in qs:
            prompt = apply_chat_template(proc, model.config, QUESTIONS[q], num_images=1)
            r = generate(model, proc, prompt, image=[small], max_tokens=40, temperature=0.0, verbose=False)
            txt = (r.text if hasattr(r, "text") else str(r)).strip()
            out[q] = txt
            if q == "expect":
                out[q + "_yes"] = bool(re.match(r"\W*yes", txt, re.I))
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

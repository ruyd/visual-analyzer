"""SigLIP2-base zero-shot shot type (google/siglip2-base-patch16-224, Apache-2.0, HF cache). JSON line per image.
Run with ~/.venvs/visual-analyzer/bin/python -I. CPU on purpose (never competes with GPU jobs): ~0.1 s/frame + ~3 s load.
pov = softmax mass on the traveler-POV prompts vs the impersonal ones (21/25 on our labelled clips, see
RESEARCH.md). Prompts are generic on purpose: don't add prompts that describe one test clip."""
import sys, os, glob, json
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor
from transformers.utils import logging as tlog

POS = ["a candid phone video of people nearby at eye level",
       "a close-up of a person doing something, filmed by a traveler",
       "a close-up of hands doing something",
       "a first-person view of a traveler among people"]
NEG = ["an aerial drone view", "a city skyline", "a large crowd seen from above",
       "a crowded street seen from a high viewpoint", "a busy street full of people, seen from a distance",
       "a professional advertisement of a model posing alone", "an empty street", "a landscape with no people",
       "an empty interior", "a close-up of an insect", "a timelapse of a city",
       "tourists in front of a famous building, seen from far away", "a building exterior"]
SHORT = {"a candid phone video of people nearby at eye level": "people at eye level",
         "a close-up of a person doing something, filmed by a traveler": "person close-up",
         "a close-up of hands doing something": "hands close-up",
         "a first-person view of a traveler among people": "first-person among people",
         "a large crowd seen from above": "crowd from above",
         "a crowded street seen from a high viewpoint": "crowd from high up",
         "a busy street full of people, seen from a distance": "distant crowd",
         "a professional advertisement of a model posing alone": "ad / posed model",
         "tourists in front of a famous building, seen from far away": "tourists far away",
         "an aerial drone view": "aerial", "a city skyline": "skyline", "a timelapse of a city": "city timelapse"}


def main():
    tlog.set_verbosity_error()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    M = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--siglip2-base-patch16-224/snapshots/*"))[0]
    m = AutoModel.from_pretrained(M, dtype=torch.float32).eval(); pr = AutoProcessor.from_pretrained(M)
    feat = lambda o: o if torch.is_tensor(o) else o.pooler_output
    with torch.no_grad():
        t = pr(text=POS + NEG, padding="max_length", max_length=64, return_tensors="pt")
        T = torch.nn.functional.normalize(feat(m.get_text_features(**t)), dim=-1)
        scale = m.logit_scale.exp()
        paths = sys.argv[1:] or [l.strip() for l in sys.stdin if l.strip()]
        for p in paths:
            try:
                x = pr(images=[Image.open(p).convert("RGB")], return_tensors="pt")["pixel_values"]
            except Exception:
                print(json.dumps({"path": p, "error": "unreadable"}), flush=True); continue
            e = torch.nn.functional.normalize(feat(m.get_image_features(pixel_values=x)), dim=-1)
            pr_ = torch.softmax((e @ T.T)[0] * scale, 0)
            top = int(pr_.argmax()); lab = (POS + NEG)[top]
            print(json.dumps({"path": p, "pov": round(float(pr_[:len(POS)].sum()), 3),
                              "shot": SHORT.get(lab, lab.replace("a ", "").replace("an ", "")),
                              "shot_p": round(float(pr_[top]), 3)}), flush=True)


if __name__ == "__main__":
    main()

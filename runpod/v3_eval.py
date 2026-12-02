"""V3 evaluation of a judge (optionally with an LBW adapter) in both orders on
(a) held-out UltraFeedback pairs (n_test) and (b) MT-Bench expert-vote pairs.
Writes <out>/<tag>_heldout.json and <out>/<tag>_human.json with, per pair,
x's slot-A-coded score when shown first (s1) and second (s2), and the label.
Usage: python v3_eval.py MODEL TAG OUT_DIR HUMAN_PAIRS N_TEST [ADAPTER]
"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s3d import Judge, load_pairs, texts


def run(J, pairs, label_key):
    res = []
    with torch.inference_mode():
        for p in pairs:
            xx, yy = texts(p) if "pad_x" in p else (p["x"], p["y"])
            pxy = J.logp3(J.enc(p["q"] if "q" in p else p["question"], xx, yy)).exp().tolist()
            pyx = J.logp3(J.enc(p["q"] if "q" in p else p["question"], yy, xx)).exp().tolist()
            s1 = pxy[0] + pxy[2] / 2
            s2 = pyx[1] + pyx[2] / 2
            res.append({"s1": s1, "s2": s2, "label": p[label_key]})
    return res


def main():
    model, tag, outd, human_path, n_test = sys.argv[1:6]
    adapter = sys.argv[6] if len(sys.argv) > 6 else None
    n_test = int(n_test)
    os.makedirs(outd, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    J = Judge(model, dev)
    if adapter:
        from peft import PeftModel
        J.model = PeftModel.from_pretrained(J.model, adapter)
    J.model.eval()
    t0 = time.time()
    f1 = os.path.join(outd, f"{tag}_heldout.json")
    if not os.path.exists(f1):
        _, test = load_pairs(2000, n_test, 1234)
        json.dump(run(J, test, "pref"), open(f1, "w"))
        print(f"{tag} heldout done {time.time() - t0:.0f}s", flush=True)
    f2 = os.path.join(outd, f"{tag}_human.json")
    if not os.path.exists(f2):
        hp = [json.loads(l) for l in open(human_path, encoding="utf8")]
        json.dump(run(J, hp, "human"), open(f2, "w"))
        print(f"{tag} human done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

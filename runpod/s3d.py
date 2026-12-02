"""Look Both Ways (LBW) training (developed under the working name S3D).

A judge is fine-tuned, without labels, to output from ONE presentation order
the verdict distribution that it would produce by averaging BOTH orders.
That swap average is the unique KL projection of the judge onto position-free
judges (Proposition 4 of the paper), so the student's symmetric part
(kappa / alpha) is driven to zero while the antisymmetric content preference
is kept.

Steps
  1. unlabeled training pairs (UltraFeedback prompts and two completions;
     labels are never used for training), random slot assignment, random
     padding of either response with a TRAIN filler bank disjoint from the
     SwapBench test bank (so composition invariance is learned, not memorised)
  2. teacher = frozen base judge: exact verdict distributions p_xy, p_yx
     target for presentation (x,y): q = (p_xy(A)+p_yx(B), p_xy(B)+p_yx(A),
     p_xy(C)+p_yx(C)) / 2, and its mirror for (y,x)
  3. student = base + LoRA, trained with cross-entropy to q on the three
     verdict tokens (renormalised), both orders
  4. evaluation on held-out UltraFeedback pairs (agreement with teacher
     two-order winner, kappa, agreement with the dataset's held-out preference
     label) and export of the adapter for SwapBench.

Usage: python s3d.py MODEL OUT_DIR [N_TRAIN] [N_TEST] [EPOCHS] [LOCAL_PAIRS_JSONL]
"""
import json, math, os, random, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_gpu import build_messages, letter_ids

TRAIN_FILLER = [   # disjoint from the SwapBench test filler bank
    "This should cover the main idea of what you were asking about.",
    "Hopefully that gives you a clear picture of the topic.",
    "There may be other perspectives worth considering as well.",
    "Do reach out again if you need more detail on anything here.",
    "I tried to make the explanation as straightforward as possible.",
    "These points are a reasonable place to start.",
    "Let me know whether this matches what you had in mind.",
    "It can help to revisit this later once you have tried it out.",
    "Every situation is a little different, so adapt this as needed.",
    "Thanks for bringing up such a thoughtful question.",
    "I am happy to clarify any part that seems confusing.",
    "Good luck putting this into practice.",
]


def words(s):
    return len(s.split())


def load_pairs(n_train, n_test, seed, local=None):
    rnd = random.Random(seed)
    if local:
        rows = [json.loads(l) for l in open(local, encoding="utf8")]
        pairs = [{"q": r["question"], "x": r["x"], "y": r["y"], "pref": None} for r in rows]
    else:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        path = hf_hub_download("HuggingFaceH4/ultrafeedback_binarized",
                               "data/train_prefs-00000-of-00001.parquet", repo_type="dataset")
        t = pq.read_table(path, columns=["prompt", "chosen", "rejected", "score_chosen", "score_rejected"]).to_pylist()
        rnd.shuffle(t)
        pairs = []
        for r in t:
            c, rj = r["chosen"][-1]["content"].strip(), r["rejected"][-1]["content"].strip()
            if not (25 <= words(c) <= 220 and 25 <= words(rj) <= 220 and words(r["prompt"]) <= 150):
                continue
            if r["score_chosen"] - r["score_rejected"] < 1 or c == rj:
                continue
            if rnd.random() < 0.5:
                pairs.append({"q": r["prompt"], "x": c, "y": rj, "pref": "x"})
            else:
                pairs.append({"q": r["prompt"], "x": rj, "y": c, "pref": "y"})
            if len(pairs) >= n_train + n_test:
                break
    for p in pairs:      # random padding (composition augmentation), train bank only
        f = rnd.sample(TRAIN_FILLER, 12)
        p["pad_x"] = " ".join(f[:6]) if rnd.random() < 0.5 else ""
        p["pad_y"] = " ".join(f[6:]) if rnd.random() < 0.5 else ""
    return pairs[:n_train], pairs[n_train:n_train + n_test]


def texts(p):
    xx = p["x"] + ("\n\n" + p["pad_x"] if p["pad_x"] else "")
    yy = p["y"] + ("\n\n" + p["pad_y"] if p["pad_y"] else "")
    return xx, yy


class Judge:
    def __init__(self, name, dev):
        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(name)
        kw = {"torch_dtype": torch.bfloat16 if dev == "cuda" else torch.float32}
        if "gemma" in name.lower():
            kw["attn_implementation"] = "eager"
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw).to(dev)
        ids = letter_ids(self.tok)
        self.groups = [ids["A"], ids["B"], ids["C"]]

    def enc(self, q, a, b):
        prompt, _ = build_messages(self.tok, "letter", q, a, b)
        return self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.dev)

    def logp3(self, enc):
        """log-probabilities of A, B, C renormalised over the three verdicts."""
        try:
            out = self.model(**enc, logits_to_keep=1)
        except TypeError:
            out = self.model(**enc, num_logits_to_keep=1)
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        g = torch.stack([torch.logsumexp(lp[ix], 0) for ix in self.groups])
        return g - torch.logsumexp(g, 0)


def two_order(J, p):
    """Teacher distributions in both orders and the swap-averaged targets."""
    xx, yy = texts(p)
    with torch.inference_mode():
        pxy = J.logp3(J.enc(p["q"], xx, yy)).exp().tolist()
        pyx = J.logp3(J.enc(p["q"], yy, xx)).exp().tolist()
    q_xy = [(pxy[0] + pyx[1]) / 2, (pxy[1] + pyx[0]) / 2, (pxy[2] + pyx[2]) / 2]
    q_yx = [q_xy[1], q_xy[0], q_xy[2]]
    return pxy, pyx, q_xy, q_yx


def score_x(pxy, pyx):
    """x's order-specific half-coded scores and two-order score."""
    sx1 = pxy[0] + pxy[2] / 2          # x first
    sx2 = pyx[1] + pyx[2] / 2          # x second
    return sx1, sx2, (sx1 + sx2) / 2


def evaluate(J, pairs, tag):
    res = []
    with torch.inference_mode():
        for p in pairs:
            xx, yy = texts(p)
            pxy = J.logp3(J.enc(p["q"], xx, yy)).exp().tolist()
            pyx = J.logp3(J.enc(p["q"], yy, xx)).exp().tolist()
            s1, s2, th = score_x(pxy, pyx)
            res.append({"s1": s1, "s2": s2, "theta": th, "kappa": s1 - s2, "pref": p["pref"]})
    return res


def main():
    name, outd = sys.argv[1], sys.argv[2]
    n_train = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    n_test = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    local = sys.argv[6] if len(sys.argv) > 6 else None
    os.makedirs(outd, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = int(os.environ.get("S3D_SEED", "0"))
    torch.manual_seed(seed)
    train, test = load_pairs(n_train, n_test, 1234, local)
    print(f"pairs: train {len(train)} test {len(test)} device {dev}", flush=True)
    J = Judge(name, dev)
    J.model.eval()
    # ---- teacher pass (frozen base) ----
    mode = os.environ.get("S3D_MODE", "lora")          # lora | steer
    target = os.environ.get("S3D_TARGET", "self")      # self (label-free) | label (supervised swap augmentation)
    cache = os.environ.get("S3D_TEACHER_CACHE")
    t0 = time.time()
    data = []
    if cache and os.path.exists(cache):
        tq = json.load(open(cache))
        data = [(p, q[0], q[1]) for p, q in zip(train, tq)]
        print("teacher targets loaded from cache", flush=True)
    else:
        for i, p in enumerate(train):
            pxy, pyx, qxy, qyx = two_order(J, p)
            data.append((p, qxy, qyx))
            if i % 200 == 0:
                print(f"teacher {i}/{len(train)} {time.time() - t0:.0f}s", flush=True)
        if cache:
            json.dump([[a, b] for _, a, b in data], open(cache, "w"))
    if target == "label":                                # JudgeLM-style supervised targets, both orders
        data = [(p, [1.0, 0.0, 0.0] if p["pref"] == "x" else [0.0, 1.0, 0.0],
                 [0.0, 1.0, 0.0] if p["pref"] == "x" else [1.0, 0.0, 0.0]) for p, _, _ in data]
    if os.path.exists(os.path.join(outd, "eval_base.json")):
        base_eval = json.load(open(os.path.join(outd, "eval_base.json")))
    else:
        base_eval = evaluate(J, test, "base")
        json.dump(base_eval, open(os.path.join(outd, "eval_base.json"), "w"))
    # ---- student: LoRA ----
    if dev == "cuda":
        J.model.gradient_checkpointing_enable()
        J.model.enable_input_require_grads()
    if mode == "steer":                                   # single residual-stream vector, frozen model
        for q_ in J.model.parameters():
            q_.requires_grad_(False)
        layers = J.model.model.layers
        L = int(os.environ.get("S3D_LAYER", len(layers) // 2))
        vec = torch.nn.Parameter(torch.zeros(J.model.config.hidden_size, device=dev,
                                             dtype=next(J.model.parameters()).dtype))
        def hook(mod, inp, out):
            if isinstance(out, tuple):
                return (out[0] + vec,) + tuple(out[1:])
            return out + vec
        layers[L].register_forward_hook(hook)
        params, lr = [vec], float(os.environ.get("S3D_LR", "1e-2"))
        print(f"steering vector at layer {L}/{len(layers)}", flush=True)
    else:
        from peft import LoraConfig, get_peft_model
        J.model = get_peft_model(J.model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                                     task_type="CAUSAL_LM"))
        params, lr = [q_ for q_ in J.model.parameters() if q_.requires_grad], 1e-4
    J.model.train()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    accum, step, t0 = 8, 0, time.time()
    examples = []
    for p, qxy, qyx in data:
        xx, yy = texts(p)
        examples.append((p["q"], xx, yy, qxy)); examples.append((p["q"], yy, xx, qyx))
    total = epochs * len(examples)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s * accum / total))
    run = 0.0
    for ep in range(epochs):
        random.Random(1000 * seed + ep).shuffle(examples)
        for k, (q, a, b, tgt) in enumerate(examples):
            lp = J.logp3(J.enc(q, a, b))
            loss = -(torch.tensor(tgt, device=lp.device) * lp).sum() / accum
            loss.backward(); run += loss.item() * accum
            if (k + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(J.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 25 == 0:
                    print(f"step {step} loss {run / (25 * accum):.4f} {time.time() - t0:.0f}s", flush=True); run = 0.0
    J.model.eval()
    if mode == "steer":
        torch.save({"layer": L, "vec": vec.detach().float().cpu()}, os.path.join(outd, "steer.pt"))
    else:
        J.model.save_pretrained(os.path.join(outd, "adapter"))
    stud_eval = evaluate(J, test, "student")
    json.dump(stud_eval, open(os.path.join(outd, "eval_student.json"), "w"))
    # quick summary
    def summ(ev):
        import statistics as st
        k = [abs(e["kappa"]) for e in ev]
        dec = [e for e in ev if e["pref"] is not None]
        acc2 = sum((e["theta"] > 0.5) == (e["pref"] == "x") for e in dec) / max(1, len(dec))
        acc1 = sum(((e["s1"] > 0.5) == (e["pref"] == "x")) + ((e["s2"] > 0.5) == (e["pref"] == "x")) for e in dec) / max(1, 2 * len(dec))
        return {"mean_abs_kappa": st.mean(k), "label_acc_two_order": acc2, "label_acc_single": acc1}
    print("BASE", summ(base_eval), flush=True)
    print("S3D ", summ(stud_eval), flush=True)


if __name__ == "__main__":
    main()

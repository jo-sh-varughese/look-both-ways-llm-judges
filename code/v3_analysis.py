"""V3 analyses: 1000-pair held-out comparison, MT-Bench expert-vote validation,
seed variability, and prompt-template robustness.  Reads the unpacked pod
archive in data/v3_out.  Writes results/v3.json."""
import glob, json, os
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "data", "v3_out")
rng = np.random.default_rng(17)


def load_eval(tag):
    p = os.path.join(OUT, "eval", f"{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def arr(e):
    s1 = np.array([x["s1"] for x in e]); s2 = np.array([x["s2"] for x in e])
    return s1, s2, (s1 + s2) / 2


def heldout(base, lbw):
    """Held-out labels ('x'/'y'); single order = average over the two random orders."""
    b1, b2, bt = arr(base); t1, t2, tt = arr(lbw)
    y = np.array([x["label"] == "x" for x in base])
    n = len(y)
    win = bt > 0.5
    folds = rng.permutation(n) % 2
    iso = np.zeros((2, n))
    for f in (0, 1):
        tr, te = folds != f, folds == f
        for k, s in enumerate((b1, b2)):
            m = IsotonicRegression(out_of_bounds="clip").fit(s[tr], bt[tr])
            iso[k, te] = m.predict(s[te])
    def stats(o1, o2, idx):
        acc = (((o1[idx] > .5) == y[idx]).mean() + ((o2[idx] > .5) == y[idx]).mean()) / 2
        agr = (((o1[idx] > .5) == win[idx]).mean() + ((o2[idx] > .5) == win[idx]).mean()) / 2
        rm = np.sqrt((((o1[idx] - bt[idx]) ** 2).mean() + ((o2[idx] - bt[idx]) ** 2).mean()) / 2)
        return np.array([acc, agr, rm])
    meth = {"base_single": (b1, 1 - (1 - b2)), "base_isotonic": (iso[0], iso[1]),
            "lbw_single": (t1, t2), "base_two_order": (bt, bt)}
    # note: s2 is already x's score when shown second
    res = {}
    idx0 = np.arange(n)
    boots = {k: [] for k in meth}
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        for k, (o1, o2) in meth.items():
            boots[k].append(stats(o1, o2, idx))
    for k, (o1, o2) in meth.items():
        v = stats(o1, o2, idx0); bb = np.array(boots[k])
        res[k] = {"acc": float(v[0]), "agree": float(v[1]), "rmse": float(v[2]),
                  "acc_ci": [float(np.percentile(bb[:, 0], 2.5)), float(np.percentile(bb[:, 0], 97.5))]}
    for ref in ("base_single", "base_isotonic", "base_two_order"):
        d = np.array(boots["lbw_single"]) - np.array(boots[ref])
        res[f"diff_vs_{ref}"] = {m: [float(d[:, i].mean()), float(np.percentile(d[:, i], 2.5)), float(np.percentile(d[:, i], 97.5)),
                                     float(min(1.0, 2 * min((d[:, i] <= 0).mean(), (d[:, i] >= 0).mean())))]
                                 for i, m in enumerate(("acc", "agree", "rmse"))}
    res["kappa_abs_base"] = float(np.abs(b1 - b2).mean()); res["kappa_abs_lbw"] = float(np.abs(t1 - t2).mean())
    res["kappa_mean_base"] = float((b1 - b2).mean()); res["kappa_mean_lbw"] = float((t1 - t2).mean())
    res["n"] = int(n)
    return res


def human(base, lbw):
    """Expert votes: h = mean human score of x.  Decisive pairs: h != 1/2."""
    b1, b2, bt = arr(base); t1, t2, tt = arr(lbw)
    h = np.array([x["label"] for x in base]); dec = h != 0.5
    yh = h > 0.5
    meth = {"base_single": (b1, b2), "base_two_order": (bt, bt), "lbw_single": (t1, t2), "lbw_two_order": (tt, tt)}
    def stats(o1, o2, idx):
        d = idx[dec[idx]]
        acc = (((o1[d] > .5) == yh[d]).mean() + ((o2[d] > .5) == yh[d]).mean()) / 2
        mae = (np.abs(o1[idx] - h[idx]).mean() + np.abs(o2[idx] - h[idx]).mean()) / 2
        return np.array([acc, mae])
    n = len(h); idx0 = np.arange(n)
    boots = {k: [] for k in meth}
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        for k, (o1, o2) in meth.items():
            boots[k].append(stats(o1, o2, idx))
    res = {"n_pairs": int(n), "n_decisive": int(dec.sum())}
    for k, (o1, o2) in meth.items():
        v = stats(o1, o2, idx0); bb = np.array(boots[k])
        res[k] = {"acc": float(v[0]), "mae": float(v[1]),
                  "acc_ci": [float(np.percentile(bb[:, 0], 2.5)), float(np.percentile(bb[:, 0], 97.5))]}
    for ref in ("base_single", "base_two_order"):
        d = np.array(boots["lbw_single"]) - np.array(boots[ref])
        res[f"diff_vs_{ref}"] = {m: [float(d[:, i].mean()), float(np.percentile(d[:, i], 2.5)), float(np.percentile(d[:, i], 97.5)),
                                     float(min(1.0, 2 * min((d[:, i] <= 0).mean(), (d[:, i] >= 0).mean())))]
                                 for i, m in enumerate(("acc", "mae"))}
    res["kappa_abs_base"] = float(np.abs(b1 - b2).mean()); res["kappa_abs_lbw"] = float(np.abs(t1 - t2).mean())
    return res


def seeds(model, base_tag):
    """Seed variability on the 1000 held-out pairs (seed 0 from v3_eval, seeds 1-2 from training runs)."""
    rows = []
    e0 = load_eval(f"{model}_lbw0_heldout")
    base = load_eval(f"{base_tag}_heldout")
    if e0 and base:
        rows.append(("0", e0))
    for s in (1, 2):
        p = os.path.join(OUT, f"lbw_{model}_s{s}", "eval_student.json")
        if os.path.exists(p):
            e = json.load(open(p))
            rows.append((str(s), [{"s1": x["s1"], "s2": x["s2"], "label": x["pref"]} for x in e]))
        elif load_eval(f"{model}_lbw{s}_heldout"):   # evaluated separately after a training timeout
            rows.append((str(s), load_eval(f"{model}_lbw{s}_heldout")))
    out = []
    for s, e in rows:
        r = heldout(base, e)
        out.append({"seed": s, "kappa_abs": r["kappa_abs_lbw"], "acc": r["lbw_single"]["acc"],
                    "agree": r["lbw_single"]["agree"], "rmse": r["lbw_single"]["rmse"]})
    return out


def template2():
    import sys
    sys.path.insert(0, HERE)
    from composition_analysis import per_stimulus, infer
    stim = pd.read_json(os.path.join(HERE, "..", "data", "composition_stimuli.jsonl"), lines=True).set_index("sid")
    res = {}
    for f in sorted(glob.glob(os.path.join(OUT, "t2", "*.jsonl"))):
        df = pd.read_json(f, lines=True)
        if len(df) < 1144:
            continue
        ps = per_stimulus(df); q = stim.loc[ps.index, "question_id"].values
        I = lambda k: infer(ps[k].values, q)
        res[df.judge.iloc[0]] = {"kappa_abs": float(np.abs(ps[["kappa00", "kappa01", "kappa10", "kappa11"]]).mean().mean()),
                                 "kappa00": float(ps.kappa00.mean()), "TOT": I("kappa_TOT"), "GAP": I("kappa_GAP"),
                                 "padA": I("padA"), "padB": I("padB"), "verb": I("verbosity_theta")}
    return res


def main():
    res = {"heldout": {}, "human": {}, "seeds": {}}
    for m in ("llama", "mistral", "qwen"):
        b, l = load_eval(f"{m}_base_heldout"), load_eval(f"{m}_lbw0_heldout")
        if b and l and len(l) == len(b):
            res["heldout"][m] = heldout(b, l)
        elif b and os.path.exists(os.path.join(OUT, f"lbw_{m}_s0", "eval_student.json")):
            e = json.load(open(os.path.join(OUT, f"lbw_{m}_s0", "eval_student.json")))
            res["heldout"][m] = heldout(b, [{"s1": x["s1"], "s2": x["s2"], "label": x["pref"]} for x in e])
        bh, lh = load_eval(f"{m}_base_human"), load_eval(f"{m}_lbw0_human")
        if bh and lh:
            res["human"][m] = human(bh, lh)
        res["seeds"][m] = seeds(m, f"{m}_base")
    res["template2"] = template2()
    json.dump(res, open(os.path.join(HERE, "..", "results", "v3.json"), "w"), indent=1)
    for m, r in res["heldout"].items():
        print(f"HELDOUT {m} n={r['n']} |k| {r['kappa_abs_base']:.3f}->{r['kappa_abs_lbw']:.3f} | acc base {r['base_single']['acc']:.3f} iso {r['base_isotonic']['acc']:.3f} lbw {r['lbw_single']['acc']:.3f} two {r['base_two_order']['acc']:.3f} | agree base {r['base_single']['agree']:.3f} lbw {r['lbw_single']['agree']:.3f} | dAcc vs single {r['diff_vs_base_single']['acc']}")
    for m, r in res["human"].items():
        print(f"HUMAN {m} n={r['n_pairs']} dec={r['n_decisive']} acc base1 {r['base_single']['acc']:.3f} base2 {r['base_two_order']['acc']:.3f} lbw1 {r['lbw_single']['acc']:.3f} | mae base1 {r['base_single']['mae']:.3f} lbw1 {r['lbw_single']['mae']:.3f} | dAcc vs single {r['diff_vs_base_single']['acc']} vs two {r['diff_vs_base_two_order']['acc']}")
    for m, s in res["seeds"].items():
        if s:
            print("SEEDS", m, [(x["seed"], round(x["kappa_abs"], 3), round(x["acc"], 3), round(x["agree"], 3)) for x in s])
    for j, v in res["template2"].items():
        print(f"T2 {j[:40]:40s} |k| {v['kappa_abs']:.3f} TOT {v['TOT'][0]:+.3f} [{v['TOT'][1]:+.3f},{v['TOT'][2]:+.3f}] padA {v['padA'][0]:+.2f} padB {v['padB'][0]:+.2f} verb {v['verb'][0]:+.3f}")


if __name__ == "__main__":
    main()

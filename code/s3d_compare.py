"""S3D versus inference-time baselines on held-out UltraFeedback pairs.

Inputs: data/s3d/<tag>/eval_base.json and eval_student.json (per pair:
x's score when shown first s1 and second s2, two-order theta, held-out
preference label).  Single-order methods draw the order at random per pair
(repeated over seeds).  Inference-time corrections are cross-fitted (2 folds).
  base_single       base judge, one random order
  base_offset       minus a constant position offset (order-signed)
  base_isotonic     order-specific isotonic calibration of the single-order
                    score to the two-order score (CalibraEval-style)
  base_two_order    both orders averaged (2x cost)
  s3d_single        S3D student, one random order
  s3d_two_order     student, both orders (2x cost; diagnostic)
Metrics: accuracy vs held-out preference, agreement with the base judge's
two-order winner, RMSE to the base two-order score, mean |kappa|.
Bootstrap 95% CIs over pairs (paired across methods).
Writes results/s3d_compare.json.
"""
import json, os, sys
import numpy as np
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(__file__)


def load(path):
    e = json.load(open(path))
    s1 = np.array([x["s1"] for x in e]); s2 = np.array([x["s2"] for x in e])
    y = np.array([x["pref"] == "x" for x in e])
    return s1, s2, (s1 + s2) / 2, y


def main(tag="s3d_llama"):
    D = os.path.join(HERE, "..", "data", "s3d", tag) if os.path.isdir(os.path.join(HERE, "..", "data", "s3d", tag)) \
        else os.path.join(HERE, "..", "data", "s3d")
    b1, b2, bth, y = load(os.path.join(D, "eval_base.json"))
    t1, t2, tth, _ = load(os.path.join(D, "eval_student.json"))
    n = len(y)
    rng = np.random.default_rng(5)
    win_ref = bth > 0.5
    folds = rng.permutation(n) % 2
    reps = 200
    preds = {k: np.zeros((reps, n)) for k in ("base_single", "base_offset", "base_isotonic", "s3d_single")}
    for r in range(reps):
        first = rng.random(n) < 0.5
        ob = np.where(first, b1, b2); ot = np.where(first, t1, t2)
        sg = np.where(first, 1.0, -1.0)
        preds["base_single"][r] = ob; preds["s3d_single"][r] = ot
        off = np.zeros(n); iso = np.zeros(n)
        for f in (0, 1):
            tr, te = folds != f, folds == f
            k = (b1[tr] - b2[tr]).mean()                      # mean kappa on the other fold
            off[te] = ob[te] - sg[te] * k / 2
            for o, so in ((True, b1), (False, b2)):          # order-specific calibration
                m = IsotonicRegression(out_of_bounds="clip").fit(so[tr], bth[tr])
                sel = te & (first == o)
                iso[sel] = m.predict(ob[sel])
        preds["base_offset"][r] = off; preds["base_isotonic"][r] = iso
    fixed = {"base_two_order": bth, "s3d_two_order": tth}

    def metrics(P, idx):
        P = P[..., idx] if P.ndim == 2 else P[idx]
        acc = ((P > 0.5) == y[idx]).mean(-1)
        agr = ((P > 0.5) == win_ref[idx]).mean(-1)
        rmse = np.sqrt(((P - bth[idx]) ** 2).mean(-1))
        return float(np.mean(acc)), float(np.mean(agr)), float(np.mean(rmse))

    out = {"n": int(n), "kappa_abs_base": float(np.abs(b1 - b2).mean()),
           "kappa_abs_s3d": float(np.abs(t1 - t2).mean()),
           "kappa_mean_base": float((b1 - b2).mean()), "kappa_mean_s3d": float((t1 - t2).mean()),
           "methods": {}}
    allm = {**preds, **fixed}
    B = 1000
    boots = {k: [] for k in allm}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        for k, P in allm.items():
            boots[k].append(metrics(P[:20] if P.ndim == 2 else P, idx))
    for k, P in allm.items():
        m = metrics(P, np.arange(n))
        bb = np.array(boots[k])
        out["methods"][k] = {"acc": m[0], "agree_two_order": m[1], "rmse_two_order": m[2],
                             "acc_ci": [float(np.percentile(bb[:, 0], 2.5)), float(np.percentile(bb[:, 0], 97.5))],
                             "agree_ci": [float(np.percentile(bb[:, 1], 2.5)), float(np.percentile(bb[:, 1], 97.5))]}
    # paired bootstrap: S3D single minus base single / isotonic (accuracy, agreement)
    for ref in ("base_single", "base_isotonic", "base_two_order"):
        d = np.array(boots["s3d_single"]) - np.array(boots[ref])
        out[f"diff_s3d_vs_{ref}"] = {"acc": [float(d[:, 0].mean()), float(np.percentile(d[:, 0], 2.5)), float(np.percentile(d[:, 0], 97.5))],
                                      "agree": [float(d[:, 1].mean()), float(np.percentile(d[:, 1], 2.5)), float(np.percentile(d[:, 1], 97.5))]}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "..", "results", f"s3d_compare_{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*(sys.argv[1:2]))

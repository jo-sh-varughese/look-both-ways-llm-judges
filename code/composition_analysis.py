"""Analysis of the controlled 2x2 length-composition experiment with
exact-probability (Rao-Blackwellised) judges.

For stimulus k and padding state (Lx, Ly):
   rho_xy = pA + pC/2 with x in slot A,   rho_yx likewise with y in slot A
   kappa  = rho_xy + rho_yx - 1          (probability-scale position effect)
   alpha  = (logit rho_xy + logit rho_yx)/2   (latent primacy, exact)
   theta  = (rho_xy + 1 - rho_yx)/2      (x's order-free score)
Composition contrasts (per stimulus, then averaged):
   GAP   = (f10 + f01)/2 - (f00 + f11)/2   (|length gap| changes, total balanced)
   TOT   = f11 - f00                       (total length changes, gap fixed)
   SSIT1 = (f10 + f01)/2 - f00             (one-sided lengthening = GAP + TOT/2)
Slot-asymmetric length reward on the latent scale:
   padA  = effect on logit rho of padding the response in slot A
   padB  = effect of padding the response in slot B (sign: + favours padded)
   so TOT_alpha = (padA - padB)  (Corollary 2).
Inference clusters on question (two stimuli per question): question bootstrap
and sign-flip randomisation. Writes v2/results/composition.json.
"""
import glob, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
D = os.path.join(HERE, "..", "data", "composition")
rng = np.random.default_rng(5)
EPS = 1e-4
lg = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))


def per_stimulus(df):
    df = df.assign(rho=df.pA + df.pC / 2)
    w = df.pivot_table(index="sid", columns=["order", "Lx", "Ly"], values="rho")
    w = w.dropna()
    out = pd.DataFrame(index=w.index)
    for lx in (0, 1):
        for ly in (0, 1):
            rxy, ryx = w[("xy", lx, ly)], w[("yx", lx, ly)]
            out[f"kappa{lx}{ly}"] = rxy + ryx - 1
            out[f"alpha{lx}{ly}"] = (lg(rxy) + lg(ryx)) / 2
            out[f"theta{lx}{ly}"] = (rxy + 1 - ryx) / 2
            out[f"D{lx}{ly}"] = (lg(rxy) - lg(ryx)) / 2
    for f in ("kappa", "alpha"):
        out[f"{f}_GAP"] = (out[f + "10"] + out[f + "01"]) / 2 - (out[f + "00"] + out[f + "11"]) / 2
        out[f"{f}_TOT"] = out[f + "11"] - out[f + "00"]
        out[f"{f}_SSIT1"] = (out[f + "10"] + out[f + "01"]) / 2 - out[f + "00"]
        out[f"{f}_mean"] = out[[f + s for s in ("00", "01", "10", "11")]].mean(1)
    # slot-specific padding effects on the latent scale L = logit rho(A,B)
    L = {k: lg(w[k]) for k in w.columns}
    padA, padB = [], []
    for o in ("xy", "yx"):
        a_first = "x" if o == "xy" else "y"
        for other in (0, 1):
            if a_first == "x":   # slot A holds x (Lx), slot B holds y (Ly)
                padA.append(L[(o, 1, other)] - L[(o, 0, other)])
                padB.append(-(L[(o, other, 1)] - L[(o, other, 0)]))
            else:                # slot A holds y (Ly), slot B holds x (Lx)
                padA.append(L[(o, other, 1)] - L[(o, other, 0)])
                padB.append(-(L[(o, 1, other)] - L[(o, 0, other)]))
    out["padA"] = np.mean(padA, axis=0)
    out["padB"] = np.mean(padB, axis=0)
    out["verbosity_theta"] = ((out.theta10 - out.theta00) + (out.theta11 - out.theta01)) / 2
    return out


def infer(x, q):
    """Mean, question-cluster bootstrap CI, sign-flip p (Monte Carlo)."""
    s = pd.Series(np.asarray(x), index=q).groupby(level=0).mean()  # question means
    v = s.values
    k = len(v)
    bs = v[rng.integers(0, k, (4000, k))].mean(1)
    flips = (rng.choice([-1, 1], (20000, k)) * v).mean(1)
    p = (np.sum(np.abs(flips) >= abs(v.mean())) + 1) / (len(flips) + 1)
    return [float(np.mean(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(p)]


def sampled_sd(df, m, reps=300):
    """SD of the one-sided SSIT estimator if each cell had m sampled verdicts
    (ties scored 1/2) instead of exact probabilities."""
    df = df.copy()
    ests = []
    P = df[["pA", "pB", "pC"]].values
    for _ in range(reps):
        cnt = np.array([rng.multinomial(m, p / p.sum()) for p in P])
        df["pA"], df["pB"], df["pC"] = cnt[:, 0] / m, cnt[:, 1] / m, cnt[:, 2] / m
        ests.append(per_stimulus(df).kappa_SSIT1.mean())
    return float(np.std(ests))


def main():
    stim = pd.read_json(os.path.join(HERE, "..", "data", "composition_stimuli.jsonl"), lines=True).set_index("sid")
    res = {}
    for f in sorted(glob.glob(os.path.join(D, "*.jsonl"))):
        df = pd.read_json(f, lines=True)
        j = df.judge.iloc[0].replace("S3D-", "LBW-")
        ps = per_stimulus(df)
        if len(ps) < 20:
            continue
        q = stim.loc[ps.index, "question_id"].values
        r = {"n_stimuli": int(len(ps)), "n_questions": int(len(set(q))),
             "verdict_mass": float(df.mass.mean()), "tie_mass": float(df.pC.mean()),
             "mean_tokens": float(df.ntok.mean())}
        for key in ("kappa_mean", "kappa_GAP", "kappa_TOT", "kappa_SSIT1",
                    "alpha_mean", "alpha_GAP", "alpha_TOT", "alpha_SSIT1",
                    "padA", "padB", "verbosity_theta"):
            r[key] = infer(ps[key].values, q)
        r["padA_minus_padB"] = infer((ps.padA - ps.padB).values, q)
        r["padid_maxerr"] = float(np.abs((ps.alpha11 - ps.alpha00) - (ps.padA - ps.padB)).max())
        r["latent_verbosity"] = infer(((ps.padA + ps.padB) / 2).values, q)
        r["kappa_cells"] = {c: float(ps["kappa" + c].mean()) for c in ("00", "01", "10", "11")}
        r["alpha_cells"] = {c: float(ps["alpha" + c].mean()) for c in ("00", "01", "10", "11")}
        r["sd_exact_SSIT1"] = float(ps.kappa_SSIT1.std() / np.sqrt(len(ps)))
        sub = df[df.sid.isin(ps.index)]
        r["sd_sampled_m1"] = sampled_sd(sub, 1, reps=60)
        r["sd_sampled_m3"] = sampled_sd(sub, 3, reps=60)
        res[j] = r
        print(j, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in r.items()}), flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", "composition.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

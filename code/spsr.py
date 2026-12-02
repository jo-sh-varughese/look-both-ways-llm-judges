"""Single-Pass Swap Reconstruction (SPSR) for exact-probability judges.

By the swap decomposition on the log-odds scale (Theorem 1c),
    logit rho(y,x) = 2 alpha(x,y) - logit rho(x,y),
so one presentation plus the pair's latent primacy alpha determines the
other order.  SPSR estimates alpha on a calibration set (constant, or a
function of order-invariant composition features) and reconstructs
    theta_hat = ( rho + 1 - sigmoid(2 alpha_hat - logit rho) ) / 2.
For unbiased means it is combined with a uniform re-judged subsample of
size b n through the difference estimator
    T = mean(theta_hat) + mean_{subsample}(theta - theta_hat),
which is unbiased for any reconstruction and has variance factor
(1-b)/b * E(theta - theta_hat)^2 instead of (1-b) * E(theta - O)^2.

Evaluation on the 2x2 composition data (each stimulus x padding state is a
pair judged in both orders).  Cross-fitted by question (5 folds).  The single
order is drawn at random per pair, as in a randomised pipeline.
Writes results/spsr.json.
"""
import glob, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression

HERE = os.path.dirname(__file__)
EPS = 1e-4
lg = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
sg = lambda x: 1 / (1 + np.exp(-x))


def pairs(df, stim):
    df = df.assign(rho=df.pA + df.pC / 2)
    w = df.pivot_table(index=["sid", "Lx", "Ly"], columns="order", values="rho").dropna().reset_index()
    w["question_id"] = stim.loc[w.sid, "question_id"].values
    nx = stim.loc[w.sid, "x"].str.split().str.len().values + w.Lx * 80
    ny = stim.loc[w.sid, "y"].str.split().str.len().values + w.Ly * 80
    w["tot"] = 0.5 * np.log(nx * ny); w["agap"] = np.abs(np.log(nx / ny))
    w["theta"] = (w.xy + 1 - w.yx) / 2            # x's two-order score
    w["alpha"] = (lg(w.xy) + lg(w.yx)) / 2
    return w


def evaluate(w, rng, reps=200, budgets=(0.1, 0.2, 0.3)):
    n = len(w)
    a_const = np.zeros(n); a_z = np.zeros(n); k_const = np.zeros(n)
    for tr, te in GroupKFold(5).split(w, groups=w.question_id):
        c = w.iloc[tr]
        a_const[te] = np.median(c.alpha)            # robust constant primacy
        lr = LinearRegression().fit(c[["tot", "agap"]], c.alpha)
        a_z[te] = lr.predict(w.iloc[te][["tot", "agap"]])
        k_const[te] = (c.xy + c.yx - 1).mean()
    out = {"n_pairs": n, "alpha_sd": float(w.alpha.std()), "alpha_median": float(np.median(w.alpha))}
    mse = {k: [] for k in ("single", "const_kappa", "spsr_const", "spsr_z")}
    est = {f"{k}_b{b}": [] for k in ("uniform", "diff_spsr_z") for b in budgets}
    for _ in range(reps):
        s = rng.random(n) < 0.5                     # True: x shown first
        rho_obs = np.where(s, w.xy, w.yx)           # slot-A score of the observed presentation
        O = np.where(s, w.xy, 1 - w.yx)             # x's single-order score
        sgn = np.where(s, 1.0, -1.0)
        recon = {}
        for name, a in (("spsr_const", a_const), ("spsr_z", a_z)):
            other = sg(2 * a - lg(rho_obs))          # reconstructed slot-A score of the swapped order
            recon[name] = np.where(s, (rho_obs + 1 - other) / 2, (other + 1 - rho_obs) / 2)
        preds = {"single": O, "const_kappa": O - sgn * k_const / 2, **recon}
        for k, p in preds.items():
            mse[k].append(np.mean((p - w.theta) ** 2))
        for b in budgets:
            R = rng.random(n) < b
            est[f"uniform_b{b}"].append(np.mean(np.where(R, w.theta, O)) - w.theta.mean())
            f = recon["spsr_z"]
            est[f"diff_spsr_z_b{b}"].append(np.mean(f) + np.mean((w.theta - f)[R]) - w.theta.mean())
    out["rmse"] = {k: float(np.sqrt(np.mean(v))) for k, v in mse.items()}
    out["mean_estimator"] = {k: {"bias": float(np.mean(v)), "sd": float(np.std(v))} for k, v in est.items()}
    return out


def main():
    stim = pd.read_json(os.path.join(HERE, "..", "data", "composition_stimuli.jsonl"), lines=True).set_index("sid")
    files = sorted(glob.glob(os.path.join(HERE, "..", "data", "composition", "*.jsonl")) +
                   glob.glob(os.path.join(HERE, "..", "data", "gpu_partial", "*.jsonl")))
    rng = np.random.default_rng(13)
    res, seen = {}, set()
    for f in files:
        df = pd.read_json(f, lines=True)
        j = df.judge.iloc[0]
        if j in seen or len(df) < 1144:
            continue
        seen.add(j)
        r = evaluate(pairs(df, stim), rng)
        res[j] = r
        print(j.split("/")[-1], "alpha med %.2f sd %.2f" % (r["alpha_median"], r["alpha_sd"]),
              "| RMSE", {k: round(v, 4) for k, v in r["rmse"].items()},
              "| sd(mean) b=0.2: uniform %.4f diffSPSR %.4f" % (r["mean_estimator"]["uniform_b0.2"]["sd"],
                                                            r["mean_estimator"]["diff_spsr_z_b0.2"]["sd"]),
              "bias %.4f" % r["mean_estimator"]["diff_spsr_z_b0.2"]["bias"], flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", "spsr.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

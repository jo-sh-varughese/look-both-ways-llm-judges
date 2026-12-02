"""Swap-on-Demand (SoD): adaptive, unbiased two-order estimation at a fraction
of the cost of judging every item twice.

Every item is judged once in a random order s_i.  A predictor f_i of the
two-order score theta_i is formed from the first verdict, the order and
order-invariant composition features (it may be biased).  The swapped
judgment is then bought with a known probability pi_i, and
        theta_hat_i = f_i + (R_i / pi_i) (theta_i - f_i),   R_i ~ Bern(pi_i).
E[theta_hat_i | first stage, second verdict] = theta_i for ANY f and any
pi_i > 0 (unbiased for the realised two-order estimand).  Its conditional
variance is (1 - pi_i)/pi_i * (theta_i - f_i)^2, minimised under a budget
mean(pi) = b by pi_i proportional to sqrt(E[(theta - f)^2 | first stage])
(Neyman allocation), clipped to [pi_min, 1].

Ground truth is the full two-order score on Arena-Hard, where both orders are
available for every item, so buying the second judgment is simulated exactly.
Predictors and allocation models are fitted on held-out models (5 folds by
model).  Compared at equal expected cost 1 + b:
  random       random order, no second judgments (b = 0 only)
  r_cpc        random order + composition offset (b = 0 only)
  subsample    second order on a uniform random fraction b; average them in
  ppi_uniform  SoD estimator with uniform pi = b
  sod          SoD estimator with Neyman pi from the first verdict
Writes results/ah_sod.json.
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(__file__)
BUDGETS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
SEEDS = 40
PI_MIN = 0.02


def feats(df, s, g):
    X = pd.DataFrame({"tot": df.tot.values, "agap": df.agap.values, "gap": df.gap.values,
                      "s": s, "grade": g})
    if df.category.nunique() > 1:
        X["cat"] = pd.factorize(df.category)[0]
    return X


def neyman(sig, b):
    """pi proportional to sig with mean b, clipped to [PI_MIN, 1] (water-filling)."""
    if b <= 0:
        return np.zeros_like(sig)
    if b >= 1:
        return np.ones_like(sig)
    sig = np.maximum(sig, 1e-6)
    lo, hi = 0.0, 1e6
    for _ in range(100):
        c = (lo + hi) / 2
        pi = np.clip(c * sig, PI_MIN, 1.0)
        lo, hi = (c, hi) if pi.mean() < b else (lo, c)
    return np.clip(((lo + hi) / 2) * sig, PI_MIN, 1.0)


def first_stage(dj, s):
    """Observed model-perspective score and slot-A grade for order s (+1: model first)."""
    obs = np.where(s > 0, dj.s2_5.values, 1 - dj.s1_5.values)
    grade = np.where(s > 0, dj.g2.values, dj.g1.values)
    return obs, grade


def run_judge(dj, rng):
    theta = dj.theta_5.values
    models = dj.model.values
    truth_m = pd.Series(theta).groupby(models).mean()
    n = len(dj)
    # Fit predictor f and error model sigma on held-out models, for both orders,
    # so that at evaluation we can look up f and sigma for the realised order.
    f = {+1: np.zeros(n), -1: np.zeros(n)}
    sg = {+1: np.zeros(n), -1: np.zeros(n)}
    kh = np.zeros(n)
    for tr, te in GroupKFold(5).split(dj, groups=models):
        c, t = dj.iloc[tr], dj.iloc[te]
        # pool both orders of the calibration models as training rows
        rows, ys = [], []
        for s in (+1, -1):
            sv = np.full(len(c), s)
            o, g = first_stage(c, sv)
            rows.append(feats(c, sv, g)); ys.append(c.theta_5.values)
        Xc, yc = pd.concat(rows, ignore_index=True), np.concatenate(ys)
        m_f = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                            min_samples_leaf=100, random_state=0).fit(Xc, yc)
        res2 = (yc - m_f.predict(Xc)) ** 2
        m_s = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                            min_samples_leaf=200, random_state=0).fit(Xc, res2)
        for s in (+1, -1):
            sv = np.full(len(t), s)
            o, g = first_stage(t, sv)
            Xt = feats(t, sv, g)
            f[s][te] = np.clip(m_f.predict(Xt), 0, 1)
            sg[s][te] = np.sqrt(np.clip(m_s.predict(Xt), 1e-6, None))
        # composition-only offset for R-CPC (order-invariant features)
        Z = c[["tot", "agap"]].copy()
        m_k = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                            min_samples_leaf=200, random_state=0).fit(Z, c.kappa_5)
        kh[te] = m_k.predict(t[["tot", "agap"]])

    def metr(est):
        pm = pd.Series(est).groupby(models).mean().reindex(truth_m.index)
        e = (pm - truth_m) * 100
        return np.abs(e).mean(), np.sqrt(np.mean((est - theta) ** 2)), np.abs(e).max()

    out = {}
    for b in BUDGETS:
        acc = {k: [] for k in ("random", "r_cpc", "subsample", "ppi_uniform", "sod")}
        spent = []
        for _ in range(SEEDS):
            s = np.where(rng.random(n) < 0.5, 1, -1)
            obs, _ = first_stage(dj, s)
            fi = np.where(s > 0, f[+1], f[-1])
            si = np.where(s > 0, sg[+1], sg[-1])
            if b == 0:
                acc["random"].append(metr(obs))
                acc["r_cpc"].append(metr(obs - s * kh / 2))
            # uniform subsample: two-order score where bought, single order elsewhere
            Ru = rng.random(n) < b
            acc["subsample"].append(metr(np.where(Ru, theta, obs)))
            # PPI with uniform pi
            if b > 0:
                pu = np.full(n, b)
                acc["ppi_uniform"].append(metr(fi + Ru / pu * (theta - fi)))
            # Swap-on-Demand: Neyman pi from predicted error
            pi = neyman(si, b)
            R = rng.random(n) < pi
            est = fi + np.where(R, (theta - fi) / np.where(pi > 0, pi, 1), 0.0)
            acc["sod"].append(metr(est))
            spent.append(R.mean())
        out[str(b)] = {k: {"mae": float(np.mean([a[0] for a in v])), "rmse": float(np.mean([a[1] for a in v])),
                           "max": float(np.mean([a[2] for a in v])), "mae_sd": float(np.std([a[0] for a in v]))}
                       for k, v in acc.items() if v}
        out[str(b)]["realised_swap_rate"] = float(np.mean(spent))
    # how concentrated is the predicted error: share of swaps going to weak verdicts
    return out


def main():
    d = pd.read_pickle(os.path.join(HERE, "..", "data", "ah_pairs.pkl"))
    rng = np.random.default_rng(2027)
    res = {}
    for j, dj in d.groupby("judge"):
        dj = dj.reset_index(drop=True)
        res[j] = run_judge(dj, rng)
        line = " | ".join(f"b={b}: " + " ".join(f"{k}={v['mae']:.2f}" for k, v in res[j][str(b)].items()
                                                  if isinstance(v, dict)) for b in ("0.0", "0.1", "0.2", "0.3", "0.5"))
        print(j, line, flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", "ah_sod.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

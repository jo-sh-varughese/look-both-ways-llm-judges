"""Monte-Carlo checks of the theory.

S1  DPL vs. probability-scale regression under (a) pure curvature: constant
    latent primacy, but quality closeness covaries with total length;
    (b) a genuine latent interaction; (c) (b) with a probit link (DPL
    misspecified); (d) (b) with an ordinal 5-grade verdict.
S2  Randomized conditional position correction: bias and item RMSE for
    k = 0, k = const, k = E[kappa|Z] (true), k = fitted, k = misspecified.
S3  Rao-Blackwellized SSIT: variance of the cell-probability estimator vs.
    1 and 3 sampled verdicts per cell.
Writes v2/results/sim_theory.json.
"""
import json, os
import numpy as np
import statsmodels.api as sm
from scipy.stats import norm

rng = np.random.default_rng(1)
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "sim_theory.json")
sig = lambda x: 1 / (1 + np.exp(-x))


def draw_pairs(n, closeness_slope):
    """z = standardized total length; content gap D shrinks with z when
    closeness_slope > 0 (long pairs are closer in quality)."""
    z = rng.normal(size=n)
    scale = 2.0 * np.exp(-closeness_slope * z)
    D = rng.normal(0, 1, n) * scale
    return z, D


def ordinal_draw(eta, cuts):
    u = rng.logistic(size=eta.shape)
    return (eta[..., None] + u[..., None] > cuts).sum(-1)


def s1(n=20000, reps=200):
    cuts3 = np.array([-0.6, 0.6])           # 3 outcomes: B, tie, A (slot-A latent)
    cuts5 = np.array([-2.0, -0.6, 0.6, 2.0])
    cfgs = {
        "curvature_only": dict(a0=0.3, a1=0.0, close=0.6, link="logit", cuts=cuts3),
        "latent_interaction": dict(a0=0.3, a1=0.25, close=0.0, link="logit", cuts=cuts3),
        "latent_interaction_probit": dict(a0=0.3, a1=0.25, close=0.0, link="probit", cuts=cuts3),
        "latent_interaction_5grade": dict(a0=0.3, a1=0.25, close=0.0, link="logit", cuts=cuts5),
        "both": dict(a0=0.3, a1=0.25, close=0.6, link="logit", cuts=cuts3),
    }
    out = {}
    for name, c in cfgs.items():
        naive, dplb = [], []
        for _ in range(reps):
            z, D = draw_pairs(n, c["close"])
            alpha = c["a0"] + c["a1"] * z
            K = len(c["cuts"])
            # slot-A latent in order 1 (x first) and order 2 (y first)
            eta1, eta2 = D + alpha, -D + alpha
            if c["link"] == "logit":
                g1, g2 = ordinal_draw(eta1, c["cuts"]), ordinal_draw(eta2, c["cuts"])
            else:
                u1, u2 = rng.normal(size=n) * 1.7, rng.normal(size=n) * 1.7
                g1 = ((eta1 + u1)[:, None] > c["cuts"]).sum(-1)
                g2 = ((eta2 + u2)[:, None] > c["cuts"]).sum(-1)
            sc = np.linspace(0, 1, K + 1)
            kappa = sc[g1] + sc[g2] - 1               # antisymmetric coding
            naive.append(sm.OLS(kappa, sm.add_constant(z)).fit().params[1])
            # DPL: x-perspective grades y_x1 = g1 (x in A), y_x2 = K - g2 (x in B)
            rows_y, rows_z = [], []
            for cc in range(1, K + 1):
                d1, d2 = (g1 >= cc), ((K - g2) >= cc)
                m = d1 != d2
                rows_y.append(d1[m].astype(float)); rows_z.append(z[m])
            Y, Z = np.concatenate(rows_y), np.concatenate(rows_z)
            b = sm.GLM(Y, sm.add_constant(Z), family=sm.families.Binomial()).fit().params
            dplb.append(b[1] / 2)
        out[name] = {"true_a1": c["a1"], "naive_kappa_slope": [float(np.mean(naive)), float(np.std(naive))],
                     "dpl_a1": [float(np.mean(dplb)), float(np.std(dplb))]}
        print("S1", name, out[name], flush=True)
    return out


def s2(n=500, reps=4000):
    """Leaderboard-style mean of n items; kappa depends on z."""
    res = {}
    # bounded design so that rho = theta +/- kappa/2 stays in [0,1] without
    # clipping (clipping would change E[kappa|z]).
    z_all = rng.uniform(-1.7, 1.7, size=(reps, n))
    theta = 0.2 + 0.6 * rng.beta(2, 2, size=(reps, n))
    kappa = 0.06 + 0.06 * z_all + rng.uniform(-0.15, 0.15, size=(reps, n))
    truth = theta.mean(1)
    s = np.where(rng.random((reps, n)) < 0.5, 1.0, -1.0)
    obs_rand = theta + s * kappa / 2
    obs_fix = theta + kappa / 2
    ks = {"k=0": 0 * z_all, "k=const": 0.06 + 0 * z_all, "k=E[kappa|z]": 0.06 + 0.06 * z_all,
          "k=misspecified": -0.1 * z_all}
    for name, k in ks.items():
        for design, obs, sg in (("random", obs_rand, s), ("fixed", obs_fix, 1.0)):
            est = obs - sg * k / 2
            err = est.mean(1) - truth
            # contrast between high-z and low-z items (e.g. verbose vs concise)
            hi = z_all > 0
            c_est = (est * hi).sum(1) / hi.sum(1) - (est * ~hi).sum(1) / (~hi).sum(1)
            c_tru = (theta * hi).sum(1) / hi.sum(1) - (theta * ~hi).sum(1) / (~hi).sum(1)
            res[f"{design}|{name}"] = {"bias": float(err.mean() * 100), "sd": float(err.std() * 100),
                                       "contrast_bias": float((c_est - c_tru).mean() * 100),
                                       "contrast_sd": float((c_est - c_tru).std() * 100),
                                       "item_rmse": float(np.sqrt(((est - theta) ** 2).mean()))}
    for k, v in res.items():
        print("S2", k, v, flush=True)
    return res


def s3(n=40, reps=4000):
    """SSIT with exact cell probabilities vs. m sampled verdicts per cell."""
    res = {}
    for m in (1, 3, "exact"):
        est = []
        for _ in range(reps):
            D = rng.normal(0, 1, n)
            a = 0.4 + rng.normal(0, 0.2, n)
            iota = 0.5
            eta = {(p, v): D + (2 * p - 1) * (a + iota * v / 2) + 0.4 * v for p in (0, 1) for v in (0, 1)}
            pr = {k: sig(e) for k, e in eta.items()}
            if m == "exact":
                Y = pr
            else:
                Y = {k: rng.binomial(m, p) / m for k, p in pr.items()}
            dk = (Y[1, 1] - Y[0, 1]) - (Y[1, 0] - Y[0, 0])
            est.append(dk.mean())
        res[str(m)] = {"mean": float(np.mean(est)), "sd": float(np.std(est))}
        print("S3", m, res[str(m)], flush=True)
    return res


if __name__ == "__main__":
    import sys
    prev = json.load(open(OUT)) if os.path.exists(OUT) else {}
    parts = sys.argv[1:] or ["S1", "S2", "S3"]
    fns = {"S1": s1, "S2": s2, "S3": s3}
    for p in parts:
        prev[p] = fns[p]()
    json.dump(prev, open(OUT, "w"), indent=1)

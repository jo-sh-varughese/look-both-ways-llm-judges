"""Stratified two-phase re-judging (double sampling for stratification, DSS)
for unbiased leaderboard means.

Phase 1: every item judged once in a random order; the first verdict defines
a stratum h (model-perspective grade x order).  Phase 2: within each stratum
of each evaluated model, a simple random subsample is re-judged in the other
order (two-order score theta observed).  Estimator for a model:
        theta_hat = sum_h (N_h / N) * mean_{re-judged in h}(theta)
which is design-unbiased given at least one re-judged item per non-empty
stratum.  Allocation: Neyman n_h proportional to N_h * S_h, with S_h the
within-stratum s.d. of theta estimated on held-out models, a floor of
`MIN_PER` items per stratum, and the total matched to the budget b * N.

Compared at equal cost with
  uniform    re-judge a uniform b-fraction; label = theta if re-judged else O
  random     b = 0, random single order (reference)
Writes results/ah_dss.json.
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from ah_swap_on_demand import first_stage

HERE = os.path.dirname(__file__)
BUDGETS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
SEEDS = 40
MIN_PER = 2


def strata_ids(grade, s, scheme):
    mg = np.where(s > 0, grade, 4 - grade)            # model-perspective grade 0..4
    if scheme == "grade_order":
        return mg * 2 + (s > 0)
    if scheme == "grade":
        return mg
    if scheme == "coarse":                             # strong loss / weak / tie / weak / strong win
        return np.select([mg == 0, mg == 4], [0, 2], 1) * 2 + (s > 0)
    raise ValueError(scheme)


def allocate(Nh, Sh, total):
    """Integer Neyman allocation with floor MIN_PER (capped at N_h)."""
    nh = np.minimum(Nh, MIN_PER).astype(float)
    rem = total - nh.sum()
    if rem > 0:
        w = Nh * np.maximum(Sh, 1e-3)
        cap = Nh - nh
        for _ in range(20):                            # water-fill with caps
            free = cap > 1e-9
            if rem <= 1e-9 or not free.any():
                break
            add = rem * w * free / (w * free).sum()
            add = np.minimum(add, cap)
            nh += add; cap -= add; rem -= add.sum()
    nh = np.floor(nh).astype(int)
    nh = np.maximum(nh, np.minimum(Nh, 1))             # >= 1 per non-empty stratum
    return np.minimum(nh, Nh)


def main():
    d = pd.read_pickle(os.path.join(HERE, "..", "data", "ah_pairs.pkl"))
    rng = np.random.default_rng(77)
    res = {}
    for j, dj in d.groupby("judge"):
        dj = dj.reset_index(drop=True)
        n, theta, models = len(dj), dj.theta_5.values, dj.model.values
        truth_m = pd.Series(theta).groupby(models).mean()
        # within-stratum s.d. of theta, from held-out models, per scheme
        Sh = {}
        for scheme in ("grade_order", "grade", "coarse"):
            sh = np.zeros((n, 10))
            for tr, te in GroupKFold(5).split(dj, groups=models):
                c = dj.iloc[tr]
                vals = []
                for s in (+1, -1):
                    sv = np.full(len(c), s); o, g = first_stage(c, sv)
                    vals.append(pd.DataFrame({"h": strata_ids(g, sv, scheme), "t": c.theta_5.values}))
                sd = pd.concat(vals).groupby("h").t.std().reindex(range(10)).fillna(0.2).values
                sh[te] = sd
            Sh[scheme] = sh[0] if False else sh
        out = {}
        for b in BUDGETS:
            acc = {"uniform": [], "dss_grade_order": [], "dss_grade": [], "dss_coarse": [], "random": []}
            used = {k: [] for k in acc}
            for _ in range(SEEDS):
                s = np.where(rng.random(n) < 0.5, 1, -1)
                obs, g = first_stage(dj, s)
                est = {}
                Ru = rng.random(n) < b
                est["uniform"] = pd.Series(np.where(Ru, theta, obs)).groupby(models).mean()
                est["random"] = pd.Series(obs).groupby(models).mean()
                used["uniform"].append(Ru.mean()); used["random"].append(0)
                for scheme in ("grade_order", "grade", "coarse"):
                    h = strata_ids(g, s, scheme)
                    vals, spent = {}, 0
                    for m in np.unique(models):
                        idx = np.where(models == m)[0]
                        hm = h[idx]
                        labs = np.unique(hm)
                        Nh = np.array([(hm == k).sum() for k in labs])
                        Sk = np.array([Sh[scheme][idx[0], k] for k in labs])
                        nh = allocate(Nh, Sk, b * len(idx))
                        tot = 0.0
                        for k, N_k, n_k in zip(labs, Nh, nh):
                            members = idx[hm == k]
                            pick = rng.choice(members, size=n_k, replace=False)
                            tot += N_k * theta[pick].mean()
                            spent += n_k
                        vals[m] = tot / len(idx)
                    est["dss_" + scheme] = pd.Series(vals)
                    used["dss_" + scheme].append(spent / n)
                for k, e in est.items():
                    err = (e.reindex(truth_m.index) - truth_m) * 100
                    acc[k].append((np.abs(err).mean(), np.sqrt((err ** 2).mean()), err.mean()))
            out[str(b)] = {k: {"mae": float(np.mean([a[0] for a in v])), "rmse": float(np.mean([a[1] for a in v])),
                               "bias": float(np.mean([a[2] for a in v])), "cost": float(np.mean(used[k]))}
                           for k, v in acc.items()}
        res[j] = out
        print(j, " | ".join(f"b={b}: " + " ".join(f"{k}={v['mae']:.2f}({v['cost']:.2f})" for k, v in out[str(b)].items()
                                                   if k != "random") for b in ("0.1", "0.2", "0.3")),
              f"| random={out['0.1']['random']['mae']:.2f}", flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", "ah_dss.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

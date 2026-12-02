"""Single-order evaluation with label-free position correction on Arena-Hard.

Ground truth is the two-order (swap-averaged) score theta_5 that the full
pipeline would report.  A single-order pipeline observes only one game.
We compare corrections calibrated on *other models'* two-order judgments
(5-fold by model, so every evaluated model is unseen at calibration):

  none        observed single-order score
  const       subtract kappa_bar / 2 (a fitted additive position offset)
  cpc         subtract kappa_hat(z)/2, kappa_hat from composition features z
  impute0     swap imputation: E[other-order score | observed verdict]
  impute      swap imputation: E[other-order score | observed verdict, z]
  random      random order per item, no correction (AlpacaEval-style)

Metrics per judge: model-level win-rate error vs. truth (points), rank
agreement, and the correlation between a model's residual error and its
verbosity (does the correction re-introduce length bias?).
Writes v2/results/ah_cpc.json.
"""
import json, os
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, pearsonr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(__file__)
FIVE = {4: 1.0, 3: 0.75, 2: 0.5, 1: 0.25, 0: 0.0}
rng = np.random.default_rng(11)


def features(df, obs):
    """z = composition features available to a single-order pipeline.
    Without obs: order-invariant (symmetric) features only, as Theorem 1
    requires for a model of kappa.  With obs: add the observed verdict."""
    X = pd.DataFrame({"tot": df.tot, "agap": df.agap})
    if obs is not None:
        X["gap"] = df.gap
    if df.category.nunique() > 1:
        X["cat"] = pd.factorize(df.category)[0]
    if obs is not None:
        g = df["g2"] if obs == 2 else df["g1"]  # observed slot-A grade
        X["grade"] = g
    return X


def single(df, obs):
    """Observed model-perspective score from one game."""
    return df.s2_5 if obs == 2 else 1 - df.s1_5


def run_judge(dj, obs):
    truth_item = dj.theta_5.values
    pred = {k: np.zeros(len(dj)) for k in ("none", "const", "cpc_lin", "cpc", "impute0", "impute")}
    khat = np.zeros(len(dj)); kbar = np.zeros(len(dj))
    sgn = 1 if obs == 2 else -1          # model in slot A (obs=2) gains +kappa/2
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(dj, groups=dj.model):
        c, t = dj.iloc[tr], dj.iloc[te]
        o = single(t, obs).values
        pred["none"][te] = o
        pred["const"][te] = o - sgn * c.kappa_5.mean() / 2
        lr = LinearRegression().fit(features(c, None), c.kappa_5)
        pred["cpc_lin"][te] = o - sgn * lr.predict(features(t, None)) / 2
        gb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                           min_samples_leaf=200, random_state=0)
        gb.fit(features(c, None), c.kappa_5)
        khat[te] = gb.predict(features(t, None)); kbar[te] = c.kappa_5.mean()
        pred["cpc"][te] = o - sgn * khat[te] / 2
        # swap imputation: other order's model-perspective score
        other_c = (1 - c.s1_5) if obs == 2 else c.s2_5
        tab = other_c.groupby((c.g2 if obs == 2 else c.g1)).mean()
        g_t = (t.g2 if obs == 2 else t.g1)
        oth0 = g_t.map(tab).fillna(other_c.mean()).values
        pred["impute0"][te] = (o + oth0) / 2
        hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                            max_leaf_nodes=31, random_state=0)
        hgb.fit(features(c, obs), other_c)
        pred["impute"][te] = (o + np.clip(hgb.predict(features(t, obs)), 0, 1)) / 2
    # random-order single pass, averaged over seeds for the metrics
    # randomized order per item; R-CPC subtracts s_i * kappa_hat(z_i)/2 with
    # s_i = +1 if the model was shown first.  Unbiased for any kappa_hat.
    rand, rcon, rcpc = [], [], []
    for s in range(20):
        pick = rng.random(len(dj)) < 0.5
        sg = np.where(pick, 1.0, -1.0)
        r = np.where(pick, dj.s2_5.values, 1 - dj.s1_5.values)
        rand.append(r); rcon.append(r - sg * kbar / 2); rcpc.append(r - sg * khat / 2)
    res = {}
    models = dj.model.values
    truth_m = pd.Series(truth_item).groupby(models).mean()
    verb = dj.groupby("model").gap.mean().reindex(truth_m.index)   # model's mean log length ratio vs baseline
    def metrics(p):
        pm = pd.Series(p).groupby(models).mean().reindex(truth_m.index)
        err = (pm - truth_m) * 100
        return {"mae": float(err.abs().mean()), "max": float(err.abs().max()),
                "bias": float(err.mean()),
                "kendall": float(kendalltau(pm, truth_m)[0]),
                "spearman": float(spearmanr(pm, truth_m)[0]),
                "item_rmse": float(np.sqrt(np.mean((p - truth_item) ** 2))),
                "err_vs_verbosity_r": float(pearsonr(err - err.mean(), verb)[0]) if err.std() > 1e-9 else 0.0}
    for k, p in pred.items():
        res[k] = metrics(p)
    for name, L in (("random", rand), ("random_const", rcon), ("random_cpc", rcpc)):
        rm = [metrics(r) for r in L]
        res[name] = {k: float(np.mean([m[k] for m in rm])) for k in rm[0]}
    res["kappa_r2"] = float(1 - np.mean((dj.kappa_5.values - khat) ** 2) / np.var(dj.kappa_5.values))
    return res


def main():
    d = pd.read_pickle(os.path.join(HERE, "..", "data", "ah_pairs.pkl"))
    out = {}
    for j, dj in d.groupby("judge"):
        dj = dj.reset_index(drop=True)
        out[j] = {f"obs{o}": run_judge(dj, o) for o in (2, 1)}
        for o in (2, 1):
            r = out[j][f"obs{o}"]
            print(j, f"obs{o}", "R2(kappa)=%.3f" % r["kappa_r2"])
            for k, v in r.items():
                if isinstance(v, dict):
                    print(f"   {k:13s} mae={v['mae']:.2f} max={v['max']:.2f} tau={v['kendall']:.3f} rmse={v['item_rmse']:.4f} rV={v['err_vs_verbosity_r']:+.2f}", flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "results", "ah_cpc.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""Targeted re-judging for per-item labels.

Random order first; then the swapped judgment is bought for a budget fraction
b of items.  Policies:
  uniform   random items (unbiased for means, no reweighting needed)
  targeted  the b fraction with the largest predicted squared discrepancy
            E[(theta - obs)^2 | first verdict, order, composition]
            (predictor fitted on held-out models)
  weakest   rule of thumb: prefer ties and weak verdicts, random within grade
Label = two-order score where bought, single-order score otherwise.
Reports item-level RMSE and label agreement with the two-order winner, and the
leaderboard MAE (to show the price of targeting for means).
Writes results/ah_targeted.json.
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from ah_swap_on_demand import feats, first_stage

HERE = os.path.dirname(__file__)
BUDGETS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
SEEDS = 20


def main():
    d = pd.read_pickle(os.path.join(HERE, "..", "data", "ah_pairs.pkl"))
    rng = np.random.default_rng(31)
    res = {}
    for j, dj in d.groupby("judge"):
        dj = dj.reset_index(drop=True)
        n, theta, models = len(dj), dj.theta_5.values, dj.model.values
        truth_m = pd.Series(theta).groupby(models).mean()
        win = np.sign(theta - 0.5)
        e2 = {+1: np.zeros(n), -1: np.zeros(n)}
        pf = {+1: np.zeros(n), -1: np.zeros(n)}   # predicted P(label flips under swap)
        for tr, te in GroupKFold(5).split(dj, groups=models):
            c, t = dj.iloc[tr], dj.iloc[te]
            rows, ys = [], []
            for s in (+1, -1):
                sv = np.full(len(c), s); o, g = first_stage(c, sv)
                rows.append(feats(c, sv, g)); ys.append((c.theta_5.values - o) ** 2)
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=200, random_state=0).fit(
                pd.concat(rows, ignore_index=True), np.concatenate(ys))
            rows_f, ys_f = [], []
            for s in (+1, -1):
                sv = np.full(len(c), s); o, g = first_stage(c, sv)
                dec = np.sign(c.theta_5.values - 0.5)
                rows_f.append(feats(c, sv, g)); ys_f.append((np.sign(o - 0.5) != dec).astype(int))
            mc = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                min_samples_leaf=200, random_state=0).fit(
                pd.concat(rows_f, ignore_index=True), np.concatenate(ys_f))
            for s in (+1, -1):
                sv = np.full(len(t), s); o, g = first_stage(t, sv)
                e2[s][te] = m.predict(feats(t, sv, g))
                pf[s][te] = mc.predict_proba(feats(t, sv, g))[:, 1]
        out = {}
        for b in BUDGETS:
            acc = {k: [] for k in ("uniform", "targeted", "weakest", "flip")}
            k = int(round(b * n))
            for _ in range(SEEDS):
                s = np.where(rng.random(n) < 0.5, 1, -1)
                obs, g = first_stage(dj, s)
                pe = np.where(s > 0, e2[+1], e2[-1])
                pfl = np.where(s > 0, pf[+1], pf[-1]) + rng.random(n) * 1e-9
                strength = np.abs(g - 2) + rng.random(n) * 0.5          # 0 = tie ... 2 = decisive
                sel = {"uniform": rng.permutation(n)[:k],
                       "targeted": np.argsort(-pe)[:k],
                       "weakest": np.argsort(strength)[:k],
                       "flip": np.argsort(-pfl)[:k]}
                for name, idx in sel.items():
                    lab = obs.copy(); lab[idx] = theta[idx]
                    pm = pd.Series(lab).groupby(models).mean().reindex(truth_m.index)
                    dec = win != 0
                    acc[name].append((np.sqrt(np.mean((lab - theta) ** 2)),
                                      np.mean(np.sign(lab[dec] - 0.5) == win[dec]),
                                      np.abs((pm - truth_m) * 100).mean()))
            out[str(b)] = {nm: {"rmse": float(np.mean([a[0] for a in v])), "agree": float(np.mean([a[1] for a in v])),
                                "mae": float(np.mean([a[2] for a in v]))} for nm, v in acc.items()}
        res[j] = out
        print(j, " | ".join(f"b={b}: " + " ".join(f"{nm}:rmse={v['rmse']:.3f},agr={v['agree']:.3f},mae={v['mae']:.2f}"
                                                   for nm, v in out[str(b)].items()) for b in ("0.0", "0.1", "0.2")), flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", "ah_targeted.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

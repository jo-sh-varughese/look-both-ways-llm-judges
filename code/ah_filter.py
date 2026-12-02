"""Consistency filtering (keep a pair only if the judge names the same winner
in both orders) on Arena-Hard: how retention and the retained data depend on
pair composition.  Writes v2/results/ah_filter.json."""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)


def main():
    d = pd.read_pickle(os.path.join(HERE, "..", "data", "ah_pairs.pkl"))
    # model-perspective strict winner per game (ties -> none)
    w1 = np.where(d.s1_3 == 0, 1, np.where(d.s1_3 == 1, -1, 0))   # game1: model in B
    w2 = np.where(d.s2_3 == 1, 1, np.where(d.s2_3 == 0, -1, 0))   # game2: model in A
    d["keep"] = (w1 == w2) & (w1 != 0)
    d["model_wins"] = w1 == 1
    d["longer_is_model"] = d.gap > 0
    out = {}
    for j, dj in d.groupby("judge"):
        q = pd.qcut(dj.tot, 5, labels=False)
        kept = dj[dj.keep]
        lw_all = ((dj.theta_3 > .5) == dj.longer_is_model)[dj.theta_3 != .5].mean()
        lw_keep = (kept.model_wins == kept.longer_is_model).mean()
        out[j] = {"retention": float(dj.keep.mean()),
                  "retention_by_tot_q": [float(dj.keep[q == k].mean()) for k in range(5)],
                  "mean_chars_all": float(np.exp(dj.tot).mean()),
                  "mean_chars_kept": float(np.exp(kept.tot).mean()),
                  "longer_wins_all_decisive": float(lw_all),
                  "longer_wins_kept": float(lw_keep)}
        print(j, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in out[j].items()})
    json.dump(out, open(os.path.join(HERE, "..", "results", "ah_filter.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""Specification check for the ordinal DPL: under Assumption 1 every cut of
the five-grade scale identifies the same latent slope.  Writes
v2/results/dpl_cuts.json (within-prompt total-length slope per cut)."""
import json, os
import pandas as pd
import statsmodels.api as sm
from ah_analysis import blow_up

HERE = os.path.dirname(__file__)


def main():
    d = pd.read_pickle(os.path.join(HERE, "..", "data", "ah_pairs.pkl"))
    out = {}
    for j, dj in d.groupby("judge"):
        b = blow_up(dj, ["tot", "agap"])
        out[j] = []
        for c in (1, 2, 3, 4):
            bc = b[b.cut == c]
            X = bc[["tot", "agap"]].copy()
            for z in ("tot", "agap"):
                X["m_" + z] = bc.groupby("uid")[z].transform("mean")
            f = sm.GLM(bc.prim, sm.add_constant(X), family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(bc.uid)[0]})
            out[j].append({"cut": c, "n": int(len(bc)), "tot": float(f.params["tot"] / 2),
                           "se": float(f.bse["tot"] / 2)})
        print(j, [(r["cut"], round(r["tot"], 3), round(r["se"], 3)) for r in out[j]], flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "results", "dpl_cuts.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

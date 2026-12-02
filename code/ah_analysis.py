"""Arena-Hard analysis: tie-coding artefact, composition of the position effect,
and the Discordant-Pair Logit (DPL) for the latent primacy function.

DPL.  For a pair with model-perspective ordinal grades y1 (model in slot B)
and y2 (model in slot A), and any cut c, let d_o = 1{y_o >= c}.  Under an
ordinal-logit judge with an arbitrary pair-specific content term D and
latent primacy alpha(z),
        Pr(d2 = 1 | d1 != d2) = sigma(2 alpha(z)),
free of D (conditional likelihood, Chamberlain 1980).  Stacking all cuts is
the blow-up-and-cluster estimator (Baetschmann et al. 2015).  Within-prompt
effects use the Mundlak device (prompt means of z as extra regressors).
Writes v2/results/ah_analysis.json.
"""
import json, os
import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
rng = np.random.default_rng(2026)


def cluster_boot_mean(x, cl, B=2000):
    """Mean with a cluster (prompt) bootstrap percentile CI."""
    df = pd.DataFrame({"x": x, "c": cl})
    g = df.groupby("c").x.agg(["sum", "count"])
    s, n = g["sum"].values, g["count"].values
    k = len(s)
    idx = rng.integers(0, k, size=(B, k))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def blow_up(d, zcols):
    """Stack discordant (pair, cut) rows for the ordinal DPL."""
    out = []
    for c in (1, 2, 3, 4):
        d1, d2 = (d.y1 >= c).astype(int), (d.y2 >= c).astype(int)
        m = d1 != d2
        sub = d.loc[m, zcols + ["uid", "pair"]].copy()
        sub["prim"] = d2[m].values
        sub["cut"] = c
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def dpl(d, zcols, mundlak=True):
    """Fit logit(Pr(prim)) = 2*alpha0 + sum 2*gamma_j z_j (+ prompt means)."""
    b = blow_up(d, zcols)
    X = b[zcols].copy()
    if mundlak:
        for z in zcols:
            X["m_" + z] = b.groupby("uid")[z].transform("mean")
    X = sm.add_constant(X)
    fit = sm.GLM(b.prim, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(b.uid)[0]})
    ci = fit.conf_int()
    res = {"n_disc_rows": int(len(b)), "n_pairs": int(b.pair.nunique())}
    for k in ["const"] + zcols:
        # report alpha-scale (half the logit coefficient)
        res[k] = [fit.params[k] / 2, ci.loc[k, 0] / 2, ci.loc[k, 1] / 2, float(fit.pvalues[k])]
    return res


def fe_ols(d, y, zcols):
    """Within-prompt OLS of a pair-level outcome on z (prompt fixed effects),
    prompt-clustered SEs."""
    Y = d[y] - d.groupby("uid")[y].transform("mean")
    X = pd.DataFrame({z: d[z] - d.groupby("uid")[z].transform("mean") for z in zcols})
    fit = sm.OLS(Y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.uid)[0]})
    ci = fit.conf_int()
    return {z: [float(fit.params[z]), float(ci.loc[z, 0]), float(ci.loc[z, 1]), float(fit.pvalues[z])] for z in zcols}


def main():
    d = pd.read_pickle(os.path.join(HERE, "..", "data", "ah_pairs.pkl"))
    d["tot_c"] = d.tot - d.tot.mean()
    d["t1"], d["t2"] = (d.v1 == "A=B").astype(float), (d.v2 == "A=B").astype(float)
    out = {"judges": {}}
    for j, dj in d.groupby("judge"):
        r = {"n_pairs": int(len(dj)), "n_prompts": int(dj.uid.nunique()),
             "n_models": int(dj.model.nunique()), "version": dj.version.iloc[0],
             "tie_rate": float((dj.t1.mean() + dj.t2.mean()) / 2)}
        for cod in ("5", "3", "slot"):
            r["kappa_" + cod] = cluster_boot_mean(dj["kappa_" + cod].values, dj.uid.values)
        # exact tie-coding identity: kappa_slot = kappa_3 - (t1 + t2)/2, per record
        r["tie_identity_maxerr"] = float(np.abs(dj.kappa_slot - (dj.kappa_3 - (dj.t1 + dj.t2) / 2)).max())
        r["discordance_rate_3"] = float((dj.s1_3 + dj.s2_3 != 1).mean())
        # composition on the probability scale, within prompt
        r["fe_kappa5"] = fe_ols(dj, "kappa_5", ["tot", "agap"])
        # latent primacy function by DPL
        r["dpl"] = dpl(dj, ["tot", "agap"])
        r["dpl_nomundlak"] = dpl(dj, ["tot", "agap"], mundlak=False)
        # robustness: near-matched lengths only (|gap| < 0.2)
        r["dpl_matched"] = dpl(dj[dj.agap < 0.2], ["tot"])
        # robustness: word-based lengths
        dw = dj.assign(tot=0.5 * np.log(dj.len_m.clip(lower=1) * dj.len_b.clip(lower=1)),
                       agap=np.abs(np.log(dj.len_m.clip(lower=1) / dj.len_b.clip(lower=1))))
        r["dpl_words"] = dpl(dw, ["tot", "agap"])
        # quintile profile of kappa_5 over total length (for the figure)
        q = pd.qcut(dj.tot, 5, labels=False)
        r["kappa5_by_tot_q"] = [cluster_boot_mean(dj.kappa_5[q == k].values, dj.uid[q == k].values) for k in range(5)]
        r["tot_q_median_chars"] = [float(np.exp(dj.tot[q == k].median())) for k in range(5)]
        qa = pd.qcut(dj.agap, 5, labels=False)
        r["kappa5_by_agap_q"] = [cluster_boot_mean(dj.kappa_5[qa == k].values, dj.uid[qa == k].values) for k in range(5)]
        out["judges"][j] = r
        print(j, {k: (np.round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                  if k in ("n_pairs", "tie_rate", "kappa_5", "kappa_slot")},
              "DPL tot:", np.round(r["dpl"]["tot"], 3), "agap:", np.round(r["dpl"]["agap"], 3),
              "matched tot:", np.round(r["dpl_matched"]["tot"], 3), flush=True)
    # pooled over judges (judge-specific intercepts via judge-mean Mundlak is not
    # needed: within-prompt design already; add judge dummies)
    out["pooled_dpl"] = dpl(d, ["tot", "agap"])
    print("pooled", np.round(out["pooled_dpl"]["tot"], 3), np.round(out["pooled_dpl"]["agap"], 3))
    json.dump(out, open(os.path.join(RES, "ah_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

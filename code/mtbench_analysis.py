"""MT-Bench replication (GPT-4 judge, turn 1) and human-label validation.

GPT-4 judged every pair in both orders (g1: model_1 in slot A; g2: model_2
in slot A).  We compute the swap decomposition, the tie-coding artefact, the
DPL for latent primacy vs. composition, and compare single-order and
two-order judge scores with expert human votes on the same pairs.
Writes v2/results/mtbench.json.
"""
import json, os, re
import numpy as np
import pandas as pd
import statsmodels.api as sm
from ah_analysis import cluster_boot_mean

HERE = os.path.dirname(__file__)
MT = os.path.join(HERE, "..", "data", "mtbench")
PA = re.compile(r"\[The Start of Assistant A's Answer\]\n(.*?)\n\[The End of Assistant A's Answer\]", re.S)
PB = re.compile(r"\[The Start of Assistant B's Answer\]\n(.*?)\n\[The End of Assistant B's Answer\]", re.S)


def load():
    rows = []
    for l in open(os.path.join(MT, "gpt-4_pair.jsonl"), encoding="utf8"):
        r = json.loads(l)
        if r["turn"] != 1 or "error" in (r["g1_winner"], r["g2_winner"]):
            continue
        a, b = PA.search(r["g1_user_prompt"]), PB.search(r["g1_user_prompt"])
        if not a or not b:
            continue
        # slot-A scores (antisymmetric, tie = 1/2)
        s1 = {"model_1": 1.0, "model_2": 0.0, "tie": 0.5}[r["g1_winner"]]
        s2 = {"model_2": 1.0, "model_1": 0.0, "tie": 0.5}[r["g2_winner"]]
        rows.append({"qid": r["question_id"], "m1": r["model_1"], "m2": r["model_2"],
                     "s1": s1, "s2": s2, "t1": float(r["g1_winner"] == "tie"),
                     "t2": float(r["g2_winner"] == "tie"),
                     "c1": len(a.group(1)), "c2": len(b.group(1))})
    d = pd.DataFrame(rows)
    d = d[(d.c1 > 0) & (d.c2 > 0)].copy()
    d["kappa"] = d.s1 + d.s2 - 1
    d["kappa_slot"] = (d.s1 == 1).astype(float) + (d.s2 == 1).astype(float) - 1
    d["theta1"] = (d.s1 + 1 - d.s2) / 2              # model_1's two-order score
    d["tot"] = 0.5 * np.log(d.c1 * d.c2)
    d["agap"] = np.abs(np.log(d.c1 / d.c2))
    return d.reset_index(drop=True)


def dpl3(d, zcols):
    """3-level DPL; model_1 perspective: y_A (m1 in slot A) and y_B (m1 in B)."""
    yA = (d.s1 * 2).astype(int)             # 2 win,1 tie,0 loss for m1 when in A
    yB = ((1 - d.s2) * 2).astype(int)       # m1 in slot B in game 2
    parts = []
    for c in (1, 2):
        dA, dB = yA >= c, yB >= c
        m = dA != dB
        sub = d.loc[m, zcols + ["qid"]].copy(); sub["prim"] = dA[m].astype(float).values
        parts.append(sub)
    b = pd.concat(parts, ignore_index=True)
    X = b[zcols].copy()
    for z in zcols:
        X["m_" + z] = b.groupby("qid")[z].transform("mean")
    X = sm.add_constant(X)
    f = sm.GLM(b.prim, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": b.qid})
    ci = f.conf_int()
    return {k: [f.params[k] / 2, ci.loc[k, 0] / 2, ci.loc[k, 1] / 2, float(f.pvalues[k])] for k in ["const"] + zcols} | {"n": int(len(b))}


def human(d):
    h = pd.read_parquet(os.path.join(MT, "human.parquet"))
    h = h[h.turn == 1]
    sc = h.winner.map({"model_a": 1.0, "model_b": 0.0, "tie": 0.5})
    # orient each vote to (m1, m2) of the GPT-4 table
    key = {}
    for i, r in d.iterrows():
        key[(r.qid, r.m1, r.m2)] = (i, 1); key[(r.qid, r.m2, r.m1)] = (i, -1)
    hs = {}
    for (q, a, b), s in zip(zip(h.question_id, h.model_a, h.model_b), sc):
        if (q, a, b) in key:
            i, o = key[(q, a, b)]
            hs.setdefault(i, []).append(s if o == 1 else 1 - s)
    idx = sorted(hs)
    H = np.array([np.mean(hs[i]) for i in idx])
    sub = d.loc[idx]
    single1 = sub.s1.values                 # m1 shown first
    single2 = 1 - sub.s2.values             # m1 shown second
    two = sub.theta1.values
    out = {"n_pairs": len(idx), "n_votes": int(sum(len(v) for v in hs.values()))}
    for name, p in (("single_m1_first", single1), ("single_m1_second", single2), ("two_order", two)):
        dec = (H != 0.5)
        out[name] = {"mae": float(np.mean(np.abs(p - H))),
                     "brier": float(np.mean((p - H) ** 2)),
                     "sign_agree": float(np.mean(np.sign(p[dec] - .5) == np.sign(H[dec] - .5)))}
    # paired bootstrap for MAE difference single (avg of the two) vs two-order
    rng = np.random.default_rng(3)
    e_s = (np.abs(single1 - H) + np.abs(single2 - H)) / 2
    e_t = np.abs(two - H)
    bs = [np.mean((e_s - e_t)[rng.integers(0, len(H), len(H))]) for _ in range(4000)]
    out["mae_gain_two_vs_single"] = [float(np.mean(e_s - e_t)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    # where does position matter most for human agreement? by total-length tercile
    q = pd.qcut(sub.tot.values, 3, labels=False)
    out["gain_by_tot_tercile"] = [float(np.mean((e_s - e_t)[q == k])) for k in range(3)]
    return out


def main():
    d = load()
    out = {"n_pairs": int(len(d)), "n_questions": int(d.qid.nunique()),
           "n_models": int(len(set(d.m1) | set(d.m2))),
           "tie_rate": float((d.t1.mean() + d.t2.mean()) / 2),
           "kappa": cluster_boot_mean(d.kappa.values, d.qid.values),
           "kappa_slot": cluster_boot_mean(d.kappa_slot.values, d.qid.values),
           "inconsistent_rate": float((d.kappa != 0).mean())}
    q = pd.qcut(d.tot, 5, labels=False)
    out["kappa_by_tot_q"] = [cluster_boot_mean(d.kappa[q == k].values, d.qid[q == k].values) for k in range(5)]
    qa = pd.qcut(d.agap, 5, labels=False)
    out["kappa_by_agap_q"] = [cluster_boot_mean(d.kappa[qa == k].values, d.qid[qa == k].values) for k in range(5)]
    out["dpl"] = dpl3(d, ["tot", "agap"])
    out["human"] = human(d)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "..", "results", "mtbench.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

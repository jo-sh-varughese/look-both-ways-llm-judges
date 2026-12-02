"""Attention mechanism analysis for the composition design.

For each presentation the verdict position's attention (mean over heads) to
four spans: slot-A content, slot-A padding, slot-B content, slot-B padding,
for every layer.  We summarise over the upper half of layers (where
decision-relevant attention concentrates) and over all layers as a check.

Per stimulus and slot s in {A, B}:
  dilution_s = attention to slot-s *content* when slot s is padded minus when
               it is not (averaged over the other slot's state and both orders)
  share_A    = attention to slot A (content + pad) / attention to both answers
We test whether padding removes attention from slot-B content more than from
slot-A content (dilution_B < dilution_A), and correlate, across stimuli, the
attention asymmetry with the verdict asymmetry padA - padB of the same model.
Writes results/mechanism.json.
"""
import glob, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
rng = np.random.default_rng(9)
EPS = 1e-4
lg = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))


def load(path, upper=True):
    rows = []
    for r in map(json.loads, open(path, encoding="utf8")):
        L = np.array(r["layers"])            # (layers, 4)
        if upper:
            L = L[L.shape[0] // 2:]
        m = L.mean(0)
        rows.append({"sid": r["sid"], "order": r["order"], "Lx": r["Lx"], "Ly": r["Ly"],
                     "Acore": m[0], "Apad": m[1], "Bcore": m[2], "Bpad": m[3]})
    return pd.DataFrame(rows)


def per_stim(d):
    """Slot-level quantities: padA_state = is the slot-A response padded."""
    d = d.copy()
    d["padSlotA"] = np.where(d.order == "xy", d.Lx, d.Ly)
    d["padSlotB"] = np.where(d.order == "xy", d.Ly, d.Lx)
    d["shareA"] = (d.Acore + d.Apad) / (d.Acore + d.Apad + d.Bcore + d.Bpad)
    g = d.groupby(["sid", "padSlotA", "padSlotB"])[["Acore", "Bcore", "shareA"]].mean().unstack([1, 2])
    out = pd.DataFrame(index=g.index)
    # dilution of own content when the slot is padded (avg over the other slot's state)
    out["dilA"] = ((g[("Acore", 1, 0)] - g[("Acore", 0, 0)]) + (g[("Acore", 1, 1)] - g[("Acore", 0, 1)])) / 2
    out["dilB"] = ((g[("Bcore", 0, 1)] - g[("Bcore", 0, 0)]) + (g[("Bcore", 1, 1)] - g[("Bcore", 1, 0)])) / 2
    # relative dilution (fraction of the unpadded attention lost)
    out["rdilA"] = out.dilA / ((g[("Acore", 0, 0)] + g[("Acore", 0, 1)]) / 2)
    out["rdilB"] = out.dilB / ((g[("Bcore", 0, 0)] + g[("Bcore", 1, 0)]) / 2)
    out["shareA_none"] = g[("shareA", 0, 0)]
    out["shareA_both"] = g[("shareA", 1, 1)]
    return out


def boot(x, q, B=4000):
    s = pd.Series(np.asarray(x, float), index=q).groupby(level=0).mean().values
    bs = s[rng.integers(0, len(s), (B, len(s)))].mean(1)
    flips = (rng.choice([-1, 1], (20000, len(s))) * s).mean(1)
    p = (np.sum(np.abs(flips) >= abs(s.mean())) + 1) / 20001
    return [float(np.mean(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(p)]


def main():
    stim = pd.read_json(os.path.join(HERE, "..", "data", "composition_stimuli.jsonl"), lines=True, dtype={"sid": str}).set_index("sid")
    res = {}
    for f in sorted(glob.glob(os.path.join(HERE, "..", "data", "mech", "mech__*.jsonl"))):
        name = os.path.basename(f)[6:-6].replace("__", "/")
        r = {}
        for tag, upper in (("upper", True), ("all", False)):
            ps = per_stim(load(f, upper)).dropna()
            q = stim.loc[ps.index, "question_id"].values
            r[tag] = {"n": int(len(ps)),
                      "rdilA": boot(ps.rdilA, q), "rdilB": boot(ps.rdilB, q),
                      "rdilA_minus_rdilB": boot(ps.rdilA - ps.rdilB, q),
                      "shareA_none": boot(ps.shareA_none, q), "shareA_both": boot(ps.shareA_both, q)}
            # link to the same model's verdicts
            vf = os.path.join(HERE, "..", "data", "composition", name.replace("/", "__") + ".jsonl")
            if os.path.exists(vf):
                import composition_analysis as ca
                v = ca.per_stimulus(pd.read_json(vf, lines=True, dtype={"sid": str}))
                j = ps.join(v[["padA", "padB"]], how="inner")
                x = (j.rdilA - j.rdilB).values; y = (j.padA - j.padB).values
                r[tag]["corr_attn_asym_vs_verdict_asym"] = float(np.corrcoef(x, y)[0, 1])
                bs = []
                for _ in range(4000):
                    i = rng.integers(0, len(x), len(x))
                    bs.append(np.corrcoef(x[i], y[i])[0, 1])
                r[tag]["corr_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                r[tag]["n_linked"] = int(len(j))
        res[name] = r
        print(name, json.dumps(r, indent=0)[:1500])
    json.dump(res, open(os.path.join(HERE, "..", "results", "mechanism.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

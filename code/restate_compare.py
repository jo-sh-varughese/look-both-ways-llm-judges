"""SwapBench under two length manipulations: content-free filler versus
restatement of the response's own points.  For each judge (and S3D student)
present in both data/composition and data/composition_restate, report the
composition contrasts and slot-specific padding effects for both padding
kinds, on all stimuli and on the faithful subset (restatements whose content
words mostly appear in the original answer).  Writes results/restate.json."""
import glob, json, os
import numpy as np
import pandas as pd
from composition_analysis import per_stimulus, infer

HERE = os.path.dirname(__file__)
KEYS = ("kappa_mean", "kappa_TOT", "kappa_GAP", "alpha_TOT", "padA", "padB", "verbosity_theta", "latent_verbosity")


def profile(path, stim, keep=None):
    df = pd.read_json(path, lines=True, dtype={"sid": str})
    ps = per_stimulus(df)
    ps.index = ps.index.astype(str)
    if keep is not None:
        ps = ps[ps.index.isin(keep)]
    q = stim.loc[ps.index, "question_id"].values
    ps["latent_verbosity"] = (ps.padA + ps.padB) / 2
    return {k: infer(ps[k].values, q) for k in KEYS} | {"n": int(len(ps))}


def main():
    stim = pd.read_json(os.path.join(HERE, "..", "data", "composition_stimuli.jsonl"), lines=True,
                        dtype={"sid": str}).set_index("sid")
    faith = json.load(open(os.path.join(HERE, "..", "data", "restate_faithfulness.json")))
    keep = [s for s, v in faith.items() if v >= 0.5]
    res = {}
    for fr in sorted(glob.glob(os.path.join(HERE, "..", "data", "composition_restate", "*.jsonl"))):
        name = os.path.basename(fr)
        ff = os.path.join(HERE, "..", "data", "composition", name)
        if not os.path.exists(ff) or sum(1 for _ in open(fr)) < 1144:
            continue
        j = pd.read_json(fr, lines=True).judge.iloc[0].replace("S3D-", "LBW-")
        res[j] = {"filler": profile(ff, stim), "restate": profile(fr, stim),
                  "filler_faithful": profile(ff, stim, keep), "restate_faithful": profile(fr, stim, keep)}
        r = res[j]
        print(f"{j[:34]:34s} TOT filler {r['filler']['kappa_TOT'][0]:+.3f} restate {r['restate']['kappa_TOT'][0]:+.3f} "
              f"(faithful {r['restate_faithful']['kappa_TOT'][0]:+.3f}) | padA/padB filler {r['filler']['padA'][0]:+.2f}/{r['filler']['padB'][0]:+.2f} "
              f"restate {r['restate']['padA'][0]:+.2f}/{r['restate']['padB'][0]:+.2f} | verbosity filler {r['filler']['verbosity_theta'][0]:+.3f} "
              f"restate {r['restate']['verbosity_theta'][0]:+.3f}", flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", "restate.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

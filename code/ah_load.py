"""Load compact Arena-Hard records into a tidy pair-level table.

Game 1 puts the baseline in slot A, game 2 puts the evaluated model in slot A
(verified from the prompt text by fetch_arenahard.py).  For each record we
compute, on an antisymmetric coding c (c(reverse v) = 1 - c(v)):
    s1, s2   slot-A scores in games 1 and 2
    kappa    = s1 + s2 - 1            (position effect of the unordered pair)
    theta    = ((1 - s1) + s2) / 2    (order-averaged preference for the model)
and the slot coding used by many pipelines ('A preferred', tie -> B).
"""
import glob, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
NORM = {"A<B": "B>A", "B<A": "A>B", "B=A": "A=B"}
FIVE = {"A>>B": 1.0, "A>B": 0.75, "A=B": 0.5, "B>A": 0.25, "B>>A": 0.0}
THREE = {"A>>B": 1.0, "A>B": 1.0, "A=B": 0.5, "B>A": 0.0, "B>>A": 0.0}
SLOT = {"A>>B": 1.0, "A>B": 1.0, "A=B": 0.0, "B>A": 0.0, "B>>A": 0.0}
GRADE = {"A>>B": 4, "A>B": 3, "A=B": 2, "B>A": 1, "B>>A": 0}   # slot-A ordinal grade

SHORT = {"gpt-4-1106-preview": "GPT-4-Turbo", "claude-3-5-sonnet-20240620": "Claude-3.5-Sonnet",
         "claude-3-opus-20240229": "Claude-3-Opus", "gemini-1.5-pro-api-0514": "Gemini-1.5-Pro",
         "llama-3-70b-instruct": "Llama-3-70B", "gpt-4.1": "GPT-4.1", "gemini-2.5": "Gemini-2.5",
         "gemini-1.5-pro-api-preview": "Gemini-1.5-Pro"}


def load(path_glob=None):
    path_glob = path_glob or os.path.join(HERE, "..", "data", "ah", "compact_*.jsonl")
    rows = []
    for f in sorted(glob.glob(path_glob)):
        version = os.path.basename(f).split("_")[1]
        for l in open(f, encoding="utf8"):
            r = json.loads(l)
            g = r["games"]
            if len(g) != 2 or not g[0] or not g[1]:
                continue
            v1, v2 = (NORM.get(x["score"], x["score"]) for x in g)
            if v1 not in FIVE or v2 not in FIVE:
                continue
            rows.append({
                "version": version, "judge": SHORT.get(r["judge"], r["judge"]),
                "model": r["model"], "baseline": r["baseline"], "uid": r["uid"],
                "category": r["category"], "v1": v1, "v2": v2,
                "len_m": g[1]["a_words"], "len_b": g[1]["b_words"],
                "chr_m": g[1]["a_chars"], "chr_b": g[1]["b_chars"],
            })
    d = pd.DataFrame(rows)
    # v2.0 judgments omit the prompt: take lengths from the released answers.
    lp = os.path.join(HERE, "..", "data", "ah", "lengths_v2.0.jsonl")
    if os.path.exists(lp):
        L = pd.read_json(lp, lines=True).drop_duplicates(["model", "uid"]).set_index(["model", "uid"])
        v2 = d.version == "arena-hard-v2.0"
        km = pd.MultiIndex.from_arrays([d.model[v2], d.uid[v2]])
        kb = pd.MultiIndex.from_arrays([d.baseline[v2], d.uid[v2]])
        d.loc[v2, "chr_m"] = L.chars.reindex(km).values
        d.loc[v2, "chr_b"] = L.chars.reindex(kb).values
        d.loc[v2, "len_m"] = L.words.reindex(km).values
        d.loc[v2, "len_b"] = L.words.reindex(kb).values
    d = d[(d.chr_m > 0) & (d.chr_b > 0)].copy()
    for name, cod in (("5", FIVE), ("3", THREE), ("slot", SLOT)):
        s1, s2 = d.v1.map(cod), d.v2.map(cod)
        d["s1_" + name], d["s2_" + name] = s1, s2
        d["kappa_" + name] = s1 + s2 - 1
        d["theta_" + name] = ((1 - s1) + s2) / 2
    d["g1"], d["g2"] = d.v1.map(GRADE), d.v2.map(GRADE)
    # model-perspective ordinal grades: game1 model is in slot B -> reverse.
    d["y1"], d["y2"] = 4 - d.g1, d.g2
    # Lengths in characters (robust across languages); words kept as a check.
    d["gap"] = np.log(d.chr_m / d.chr_b)          # signed (antisymmetric)
    d["agap"] = d.gap.abs()                        # |gap|  (symmetric)
    d["tot"] = 0.5 * np.log(d.chr_m * d.chr_b)     # mean log length (symmetric)
    d["pair"] = d.judge + "|" + d.model + "|" + d.uid
    return d.reset_index(drop=True)


if __name__ == "__main__":
    d = load()
    print(d.shape)
    print(d.groupby("judge").size())

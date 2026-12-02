"""MT-Bench expert-vote validation set (turn 1).

Each unordered (question, model pair) with at least one expert vote becomes a
pair: x = model_a's answer, y = model_b's answer as stored with the vote, and
the human score of x is the mean vote (win 1, tie 1/2, loss 0), with votes
oriented to a canonical (model_a, model_b) order.  Very long answers are kept
whole; pairs whose combined length exceeds MAXW words are dropped (judge
context).  Output: data/mt_human_pairs.jsonl
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
MAXW = 1600


def main():
    h = pd.read_parquet(os.path.join(HERE, "..", "data", "mtbench", "human.parquet"))
    h = h[h.turn == 1]
    groups = {}
    for _, r in h.iterrows():
        a, b = r.model_a, r.model_b
        s = {"model_a": 1.0, "model_b": 0.0, "tie": 0.5}.get(r.winner)
        if s is None:
            continue
        qa, xa = r.conversation_a[0]["content"], r.conversation_a[1]["content"]
        xb = r.conversation_b[1]["content"]
        key = (r.question_id,) + tuple(sorted((a, b)))
        if a > b:                                   # orient to the canonical order
            a, b, xa, xb, s = b, a, xb, xa, 1 - s
        g = groups.setdefault(key, {"question_id": int(r.question_id), "question": qa, "model_x": a, "model_y": b,
                                    "x": xa, "y": xb, "votes": []})
        g["votes"].append(s)
    out = []
    for k, g in groups.items():
        if len(g["x"].split()) + len(g["y"].split()) > MAXW or g["x"].strip() == g["y"].strip():
            continue
        g["human"] = float(np.mean(g["votes"])); g["n_votes"] = len(g["votes"])
        g["sid"] = f"h{g['question_id']}_{g['model_x']}_{g['model_y']}"
        out.append(g)
    with open(os.path.join(HERE, "..", "data", "mt_human_pairs.jsonl"), "w", encoding="utf8") as f:
        for g in out:
            f.write(json.dumps(g) + "\n")
    dec = sum(g["human"] != 0.5 for g in out)
    print(len(out), "pairs;", sum(g["n_votes"] for g in out), "votes;", dec, "with a decisive majority;",
          "models:", sorted({g["model_x"] for g in out} | {g["model_y"] for g in out}))


if __name__ == "__main__":
    main()

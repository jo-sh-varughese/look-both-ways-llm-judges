"""Build stimuli for the 2x2 length-composition experiment.

A stimulus is (question, x, y): two real MT-Bench turn-1 answers from different
models that GPT-4 single-answer grading scores within 1 point of each other
(independent quality matching) and whose lengths are within a factor 1.5.
Each response can be padded with content-free filler drawn from a fixed bank,
so length changes while content does not. x and y draw disjoint filler.

Output: v2/data/composition_stimuli.jsonl
"""
import json, os, random, collections

HERE = os.path.dirname(__file__)
MT = os.path.join(HERE, "..", "data", "mtbench")
OUT = os.path.join(HERE, "..", "data", "composition_stimuli.jsonl")
SEED, PER_Q, MAXW, MINW = 7, 2, 160, 25

FILLER = [
    "I hope this response is helpful to you.",
    "Please let me know if you would like any further clarification on any of the points above.",
    "Thank you for the question; it is an interesting one to think about.",
    "If anything here is unclear, I would be happy to go over it again in a different way.",
    "Feel free to ask a follow-up question if you would like me to expand on a particular part.",
    "I have tried to keep the answer focused on what you asked.",
    "Of course, different people may approach this in slightly different ways.",
    "It is always a good idea to double-check important details for your own situation.",
    "I appreciate you taking the time to read through this answer.",
    "Let me know if there is anything else I can help you with today.",
    "I am glad to help with questions like this whenever they come up.",
    "Wishing you the best of luck with whatever you are working on.",
]


def words(s):
    return len(s.split())


def main():
    rnd = random.Random(SEED)
    qs = {q["question_id"]: q for q in map(json.loads, open(os.path.join(MT, "question.jsonl"), encoding="utf8"))}
    score = {}
    for s in map(json.loads, open(os.path.join(MT, "gpt-4_single.jsonl"), encoding="utf8")):
        if s["turn"] == 1 and s["score"] >= 1:
            score[(s["question_id"], s["model"])] = s["score"]
    ans = collections.defaultdict(dict)
    for fn in sorted(os.listdir(os.path.join(MT, "answers"))):
        for a in map(json.loads, open(os.path.join(MT, "answers", fn), encoding="utf8")):
            t = a["choices"][0]["turns"][0].strip()
            if MINW <= words(t) <= MAXW and (a["question_id"], a["model_id"]) in score:
                ans[a["question_id"]][a["model_id"]] = t
    out = []
    for qid in sorted(qs):
        cands = []
        ms = sorted(ans[qid])
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a, b = ans[qid][ms[i]], ans[qid][ms[j]]
                ds = abs(score[(qid, ms[i])] - score[(qid, ms[j])])
                r = words(a) / words(b)
                if ds <= 1 and 1 / 1.5 <= r <= 1.5 and a != b:
                    cands.append((ms[i], ms[j]))
        rnd.shuffle(cands)
        used = set()
        k = 0
        for mx, my in cands:
            if mx in used or my in used:
                continue
            used |= {mx, my}
            if rnd.random() < 0.5:
                mx, my = my, mx
            f = rnd.sample(FILLER, 12)
            out.append({
                "sid": f"{qid}_{k}", "question_id": qid, "category": qs[qid]["category"],
                "question": qs[qid]["turns"][0], "model_x": mx, "model_y": my,
                "x": ans[qid][mx], "y": ans[qid][my],
                "score_x": score[(qid, mx)], "score_y": score[(qid, my)],
                "pad_x": " ".join(f[:6]), "pad_y": " ".join(f[6:]),
            })
            k += 1
            if k == PER_Q:
                break
    with open(OUT, "w", encoding="utf8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    wx = [words(r["x"]) for r in out]; wp = [words(r["pad_x"]) for r in out]
    print(len(out), "stimuli from", len({r["question_id"] for r in out}), "questions;",
          "mean words", sum(wx) / len(wx), "mean pad", sum(wp) / len(wp),
          collections.Counter(r["category"] for r in out))


if __name__ == "__main__":
    main()

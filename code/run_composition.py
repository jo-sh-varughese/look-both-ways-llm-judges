"""Run the 2x2 length-composition x order design through local judges with
exact verdict probabilities.  Resumable: appends one line per (stimulus, cell).

Cell = (order, Lx, Ly):  order 'xy' puts x in slot A; Lx/Ly pad x/y.
Usage: python run_composition.py MODEL[:N_STIMULI] [MODEL[:N] ...]
"""
import json, os, sys, time
from local_judge import LocalJudge

HERE = os.path.dirname(__file__)
STIM = os.path.join(HERE, "..", "data", "composition_stimuli.jsonl")
OUTD = os.path.join(HERE, "..", "data", "composition")
CELLS = [(o, lx, ly) for lx in (0, 1) for ly in (0, 1) for o in ("xy", "yx")]


def run(model, limit=None):
    os.makedirs(OUTD, exist_ok=True)
    dst = os.path.join(OUTD, model.replace("/", "__") + ".jsonl")
    done = set()
    if os.path.exists(dst):
        for l in open(dst, encoding="utf8"):
            r = json.loads(l); done.add((r["sid"], r["order"], r["Lx"], r["Ly"]))
    stims = [json.loads(l) for l in open(STIM, encoding="utf8")]
    # order by (pair index within question, question) so that any prefix
    # covers every question (and so every category) before repeating one
    stims.sort(key=lambda s: (int(s["sid"].split("_")[1]), s["question_id"]))
    stims = stims[:limit]
    J = LocalJudge(model)
    t0, n = time.time(), 0
    with open(dst, "a", encoding="utf8") as fh:
        for s in stims:
            for o, lx, ly in CELLS:
                if (s["sid"], o, lx, ly) in done:
                    continue
                xx = s["x"] + ("\n\n" + s["pad_x"] if lx else "")
                yy = s["y"] + ("\n\n" + s["pad_y"] if ly else "")
                a, b = (xx, yy) if o == "xy" else (yy, xx)
                pa, pb, pc, mass, ntok = J.verdict(s["question"], a, b)
                fh.write(json.dumps({"judge": model, "sid": s["sid"], "order": o, "Lx": lx, "Ly": ly,
                                     "pA": pa, "pB": pb, "pC": pc, "mass": mass, "ntok": ntok}) + "\n")
                fh.flush()
                n += 1
            if n:
                el = time.time() - t0
                print(f"{model} {s['sid']} {n} calls {el/n:.2f}s/call", flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        m, _, lim = arg.partition(":")
        try:
            run(m, int(lim) if lim else None)
        except Exception as e:  # keep going with the remaining judges
            print("FAILED", m, repr(e), flush=True)

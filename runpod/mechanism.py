"""Where does the verdict token look?  For each stimulus and padding cell,
the attention of the final (verdict) position to the two answer spans,
averaged over heads, for every layer.  Spans are located by character
offsets of the answers inside the rendered prompt.

Per presentation we record, per layer: attention mass on slot A's answer,
on slot B's answer, and the token counts of each span (so mass per token is
recoverable), separately for the original-content part and the padding.
Output: one jsonl per model.  Usage:
    python mechanism.py MODEL OUT_DIR STIMULI [LIMIT]
"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from judge_gpu import SYSTEM, TEMPLATE, CELLS


def spans(prompt, pieces, offsets):
    """Token index ranges for each (start_char, end_char) piece."""
    out = []
    for (cs, ce) in pieces:
        if ce <= cs:
            out.append((0, 0)); continue
        idx = [i for i, (a, b) in enumerate(offsets) if b > cs and a < ce]
        out.append((idx[0], idx[-1] + 1) if idx else (0, 0))
    return out


def main():
    name, outd, stim_path = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    os.makedirs(outd, exist_ok=True)
    dst = os.path.join(outd, "mech__" + name.replace("/", "__") + ".jsonl")
    done = set()
    if os.path.exists(dst):
        for l in open(dst, encoding="utf8"):
            r = json.loads(l); done.add((r["sid"], r["order"], r["Lx"], r["Ly"]))
    stims = [json.loads(l) for l in open(stim_path, encoding="utf8")]
    stims.sort(key=lambda s: (int(s["sid"].split("_")[1]), s["question_id"]))
    stims = stims[:limit]
    tok = AutoTokenizer.from_pretrained(name)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
        attn_implementation="eager").to(dev).eval()
    t0, n = time.time(), 0
    with open(dst, "a", encoding="utf8") as fh:
        for s in stims:
            for o, lx, ly in CELLS:
                if (s["sid"], o, lx, ly) in done:
                    continue
                parts = {}
                xx, yy = s["x"], s["y"]
                xpad = ("\n\n" + s["pad_x"]) if lx else ""
                ypad = ("\n\n" + s["pad_y"]) if ly else ""
                if o == "xy":
                    a_core, a_pad, b_core, b_pad = xx, xpad, yy, ypad
                else:
                    a_core, a_pad, b_core, b_pad = yy, ypad, xx, xpad
                user = TEMPLATE.format(q=s["question"], a=a_core + a_pad, b=b_core + b_pad)
                msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                ia = prompt.index("[The Start of Assistant A's Answer]\n") + len("[The Start of Assistant A's Answer]\n")
                ib = prompt.index("[The Start of Assistant B's Answer]\n") + len("[The Start of Assistant B's Answer]\n")
                pieces = [(ia, ia + len(a_core)), (ia + len(a_core), ia + len(a_core) + len(a_pad)),
                          (ib, ib + len(b_core)), (ib + len(b_core), ib + len(b_core) + len(b_pad))]
                enc = tok(prompt, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
                offs = enc.pop("offset_mapping")[0].tolist()
                sp = spans(prompt, pieces, offs)
                with torch.inference_mode():
                    out = model(**{k: v.to(dev) for k, v in enc.items()}, output_attentions=True)
                rec = {"judge": name, "sid": s["sid"], "order": o, "Lx": lx, "Ly": ly,
                       "ntok": enc["input_ids"].shape[1],
                       "len": [b - a for a, b in sp], "layers": []}
                for att in out.attentions:             # (1, heads, T, T)
                    last = att[0, :, -1, :].float().mean(0)   # mean over heads
                    rec["layers"].append([float(last[a:b].sum()) for a, b in sp])
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                n += 1
                del out
            print(f"mech {name} {s['sid']} {n} {(time.time() - t0) / max(n, 1):.2f}s/call", flush=True)


if __name__ == "__main__":
    main()

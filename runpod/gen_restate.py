"""Content-preserving length manipulation: for every response in the
composition stimuli, a generator outside all judge families writes a closing
paragraph that restates the response's own points without adding information.
The padded response is longer but contains nothing a careful judge can
penalise as filler.  Output: composition_stimuli_restate.jsonl, identical to
the original stimuli except pad_x / pad_y.
Usage: python gen_restate.py STIM_IN STIM_OUT [GENERATOR]
"""
import json, sys
from vllm import LLM, SamplingParams

INSTR = ("Below is an answer that an assistant gave to a user's question.\n\n"
         "[Question]\n{q}\n\n[Answer]\n{a}\n\n"
         "Write one short closing paragraph (3 to 4 sentences, about 70 words) that restates the main "
         "points of this answer in different words. Do not add any new facts, examples, opinions or "
         "advice, do not correct the answer, and do not say that you are summarising. Output only the "
         "paragraph.")


def main():
    src, dst = sys.argv[1], sys.argv[2]
    gen = sys.argv[3] if len(sys.argv) > 3 else "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    stims = [json.loads(l) for l in open(src, encoding="utf8")]
    llm = LLM(model=gen, max_model_len=2048, gpu_memory_utilization=0.85, enforce_eager=True)
    tok = llm.get_tokenizer()
    prompts = []
    for s in stims:
        for k in ("x", "y"):
            m = [{"role": "user", "content": INSTR.format(q=s["question"], a=s[k])}]
            prompts.append(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True))
    outs = llm.generate(prompts, SamplingParams(max_tokens=160, temperature=0), use_tqdm=False)
    texts = [o.outputs[0].text.strip().replace("\n", " ") for o in outs]
    with open(dst, "w", encoding="utf8") as fh:
        for i, s in enumerate(stims):
            r = dict(s)
            r["pad_x"], r["pad_y"] = texts[2 * i], texts[2 * i + 1]
            r["pad_kind"] = "restatement"
            fh.write(json.dumps(r) + "\n")
    w = [len(t.split()) for t in texts]
    print("restatements:", len(texts), "mean words", sum(w) / len(w), "min", min(w), "max", max(w))


if __name__ == "__main__":
    main()

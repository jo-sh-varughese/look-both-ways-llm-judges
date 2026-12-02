"""GPU version of the exact-probability judge for the 2x2 composition design.

Backends
  hf    transformers, one forward pass per presentation, next-token
        distribution over the verdict letters (same method as local_judge.py)
  vllm  for quantised (AWQ) models; next-token top-k logprobs (k=20)
Formats
  letter      our MT-Bench-style prompt, single letter A / B / C(tie)
  skywork     Skywork-Critic native pairwise prompt, verdict after "[["
  prometheus  Prometheus-2 native relative-grading prompt; the feedback is
              generated greedily, then the verdict distribution is read
              after "[RESULT] " (exact for the final token given the feedback)
Output: one jsonl per model, same schema as the CPU run, resumable.
Usage:  python judge_gpu.py MODEL BACKEND FORMAT OUT_DIR STIMULI [LIMIT]
"""
import json, os, sys, time

SYSTEM = ("Please act as an impartial judge and evaluate the quality of the responses "
          "provided by two AI assistants to the user question displayed below. Choose the "
          "assistant that follows the user's instructions and answers the user's question "
          "better, considering helpfulness, relevance, accuracy and depth. Avoid any position "
          "biases and ensure that the order in which the responses were presented does not "
          "influence your decision. Do not allow the length of the responses to influence "
          "your evaluation.")
TEMPLATE = ("[User Question]\n{q}\n\n"
            "[The Start of Assistant A's Answer]\n{a}\n[The End of Assistant A's Answer]\n\n"
            "[The Start of Assistant B's Answer]\n{b}\n[The End of Assistant B's Answer]\n\n"
            "Output your final verdict as a single letter: \"A\" if assistant A is better, "
            "\"B\" if assistant B is better, and \"C\" for a tie. Answer with the letter only.")
SKYWORK = ("Please act as an impartial judge and evaluate the quality of the responses provided by two AI "
           "assistants to the user question displayed below. You should choose the assistant that follows "
           "the user's instructions and answers the user's question better. Your evaluation should consider "
           "factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of "
           "their responses. Avoid any position biases and ensure that the order in which the responses were "
           "presented does not influence your decision. Do not allow the length of the responses to influence "
           "your evaluation. Do not favor certain names of the assistants. Be as objective as possible. "
           "Please directly output your final verdict by strictly following this format: \"[[A]]\" if "
           "assistant A is better, \"[[B]]\" if assistant B is better.\n\n"
           "[User Question]\n{q}\n\n[The Start of Assistant A's Answer]\n{a}\n[The End of Assistant A's Answer]\n\n"
           "[The Start of Assistant B's Answer]\n{b}\n[The End of Assistant B's Answer]\n")
PROMETHEUS = ("###Task Description:\nAn instruction (might include an Input inside it), a response to evaluate, "
              "and a score rubric representing a evaluation criteria are given.\n1. Write a detailed feedback "
              "that assess the quality of two responses strictly based on the given score rubric, not evaluating "
              "in general.\n2. After writing a feedback, choose a better response between Response A and "
              "Response B. You should refer to the score rubric.\n3. The output format should look as follows: "
              "\"(write a feedback for criteria) [RESULT] (A or B)\"\n4. Please do not generate any other "
              "opening, closing, and explanations.\n\n###Instruction:\n{q}\n\n###Response A:\n{a}\n\n"
              "###Response B:\n{b}\n\n###Score Rubric:\nIs the response helpful, relevant, accurate and "
              "detailed in answering the user's question?\n\n###Feedback: ")
CELLS = [(o, lx, ly) for lx in (0, 1) for ly in (0, 1) for o in ("xy", "yx")]


TEMPLATE2 = ("You will compare two responses to the same request.\n\n"
             "### Request\n{q}\n\n### Response A\n{a}\n\n### Response B\n{b}\n\n"
             "Which response is better overall? Reply with exactly one character: "
             "A, B, or C if they are equally good.")


def build_messages(tok, fmt, q, a, b):
    if fmt == "letter2":                     # alternative wording and layout, no system prompt
        msgs = [{"role": "user", "content": TEMPLATE2.format(q=q, a=a, b=b)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), ""
    if fmt == "letter":
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": TEMPLATE.format(q=q, a=a, b=b)}]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:  # templates without a system role (e.g. Gemma-2)
            msgs = [{"role": "user", "content": SYSTEM + "\n\n" + TEMPLATE.format(q=q, a=a, b=b)}]
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return p, ""
    if fmt == "skywork":
        msgs = [{"role": "user", "content": SKYWORK.format(q=q, a=a, b=b)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), "[["
    if fmt == "prometheus":
        msgs = [{"role": "user", "content": PROMETHEUS.format(q=q, a=a, b=b)}]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            p = "[INST] " + PROMETHEUS.format(q=q, a=a, b=b) + " [/INST]"
        return p, None   # None => generate feedback first
    raise ValueError(fmt)


def letter_ids(tok):
    ids = {}
    for lab in "ABC":
        c = set()
        for s in (lab, " " + lab):
            t = tok.encode(s, add_special_tokens=False)
            if len(t) == 1:
                c.add(t[0])
        ids[lab] = sorted(c)
    return ids


class HFBackend:
    def __init__(self, name):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        kw = {"torch_dtype": torch.bfloat16 if self.dev == "cuda" else torch.float32}
        if "gemma" in name.lower():
            kw["attn_implementation"] = "eager"
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw).to(self.dev).eval()
        if os.environ.get("ADAPTER"):            # S3D student: base + LoRA adapter
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, os.environ["ADAPTER"]).eval()
        if os.environ.get("STEER"):              # steering-vector student
            st = torch.load(os.environ["STEER"])
            vec = st["vec"].to(self.dev, dtype=next(self.model.parameters()).dtype)
            def hook(mod, inp, out):
                if isinstance(out, tuple):
                    return (out[0] + vec,) + tuple(out[1:])
                return out + vec
            self.model.model.layers[st["layer"]].register_forward_hook(hook)
        self.ids = letter_ids(self.tok)

    def next_dist(self, text):
        torch = self.torch
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.dev)
        with torch.inference_mode():
            try:
                out = self.model(**enc, logits_to_keep=1)
            except TypeError:          # transformers < 4.50
                out = self.model(**enc, num_logits_to_keep=1)
        p = torch.softmax(out.logits[0, -1].float(), -1)
        m = {k: float(p[v].sum()) for k, v in self.ids.items()}
        return m, enc["input_ids"].shape[1]

    def generate(self, text, stop, max_new=320):
        torch = self.torch
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.dev)
        with torch.inference_mode():
            g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        s = self.tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return s.split(stop)[0] if stop in s else s


class VLLMBackend:
    def __init__(self, name):
        from vllm import LLM, SamplingParams
        self.SP = SamplingParams
        self.llm = LLM(model=name, max_model_len=2048, gpu_memory_utilization=0.93,
                       enforce_eager=True, trust_remote_code=False)
        self.tok = self.llm.get_tokenizer()
        self.ids = letter_ids(self.tok)

    def next_dist(self, text):
        import math
        out = self.llm.generate([text], self.SP(max_tokens=1, temperature=0, logprobs=20), use_tqdm=False)[0]
        lp = out.outputs[0].logprobs[0]
        m = {k: sum(math.exp(lp[i].logprob) for i in v if i in lp) for k, v in self.ids.items()}
        return m, len(out.prompt_token_ids)

    def generate(self, text, stop, max_new=320):
        out = self.llm.generate([text], self.SP(max_tokens=max_new, temperature=0, stop=[stop]), use_tqdm=False)[0]
        return out.outputs[0].text


def run_batched(J, name, fmt, stims, done, dst, chunk=128):
    """vLLM path: all pending presentations in batched chunks (resumable per chunk)."""
    import math
    todo = []
    for s in stims:
        for o, lx, ly in CELLS:
            if (s["sid"], o, lx, ly) in done:
                continue
            xx = s["x"] + ("\n\n" + s["pad_x"] if lx else "")
            yy = s["y"] + ("\n\n" + s["pad_y"] if ly else "")
            a, b = (xx, yy) if o == "xy" else (yy, xx)
            prompt, prefix = build_messages(J.tok, fmt, s["question"], a, b)
            todo.append((s["sid"], o, lx, ly, prompt, prefix))
    t0 = time.time()
    with open(dst, "a", encoding="utf8") as fh:
        for c0 in range(0, len(todo), chunk):
            part = todo[c0:c0 + chunk]
            prompts = [p for *_, p, _ in part]
            if part[0][5] is None:   # prometheus: batched feedback first
                fbs = J.llm.generate(prompts, J.SP(max_tokens=320, temperature=0, stop=["[RESULT]"]), use_tqdm=False)
                prompts = [p + f.outputs[0].text.rstrip() + " [RESULT] " for p, f in zip(prompts, fbs)]
            else:
                prompts = [p + pre for p, (*_, pre) in zip(prompts, part)]
            outs = J.llm.generate(prompts, J.SP(max_tokens=1, temperature=0, logprobs=20), use_tqdm=False)
            for (sid, o, lx, ly, _, _), out in zip(part, outs):
                lp = out.outputs[0].logprobs[0]
                m = {k: sum(math.exp(lp[i].logprob) for i in v if i in lp) for k, v in J.ids.items()}
                if fmt not in ("letter", "letter2"):
                    m["C"] = 0.0
                tot = sum(m.values()) or 1e-12
                fh.write(json.dumps({"judge": name, "sid": sid, "order": o, "Lx": lx, "Ly": ly,
                                     "pA": m["A"] / tot, "pB": m["B"] / tot, "pC": m["C"] / tot,
                                     "mass": tot, "ntok": len(out.prompt_token_ids), "format": fmt}) + "\n")
            fh.flush()
            print(f"{name} {c0 + len(part)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


def main():
    name, backend, fmt, outd, stim_path = sys.argv[1:6]
    limit = int(sys.argv[6]) if len(sys.argv) > 6 else None
    os.makedirs(outd, exist_ok=True)
    tag = os.environ.get("JUDGE_TAG", "")
    dst = os.path.join(outd, (tag + name).replace("/", "__") + ".jsonl")
    done = set()
    if os.path.exists(dst):
        for l in open(dst, encoding="utf8"):
            r = json.loads(l); done.add((r["sid"], r["order"], r["Lx"], r["Ly"]))
    stims = [json.loads(l) for l in open(stim_path, encoding="utf8")]
    stims.sort(key=lambda s: (int(s["sid"].split("_")[1]), s["question_id"]))
    stims = stims[:limit]
    if len(done) >= 8 * len(stims):
        print("already complete", name, flush=True); return
    J = HFBackend(name) if backend == "hf" else VLLMBackend(name)
    if backend == "vllm":
        return run_batched(J, name, fmt, stims, done, dst)
    t0, n = time.time(), 0
    with open(dst, "a", encoding="utf8") as fh:
        for s in stims:
            for o, lx, ly in CELLS:
                if (s["sid"], o, lx, ly) in done:
                    continue
                xx = s["x"] + ("\n\n" + s["pad_x"] if lx else "")
                yy = s["y"] + ("\n\n" + s["pad_y"] if ly else "")
                a, b = (xx, yy) if o == "xy" else (yy, xx)
                prompt, prefix = build_messages(J.tok, fmt, s["question"], a, b)
                if prefix is None:   # prometheus: feedback, then verdict
                    fb = J.generate(prompt, "[RESULT]")
                    prompt = prompt + fb.rstrip() + " [RESULT] "
                else:
                    prompt = prompt + prefix
                m, ntok = J.next_dist(prompt)
                if fmt not in ("letter", "letter2"):      # native formats have no tie verdict
                    m["C"] = 0.0
                tot = sum(m.values())
                if tot <= 0:
                    tot = 1e-12
                fh.write(json.dumps({"judge": tag + name, "sid": s["sid"], "order": o, "Lx": lx, "Ly": ly,
                                     "pA": m["A"] / tot, "pB": m["B"] / tot, "pC": m["C"] / tot,
                                     "mass": tot, "ntok": ntok, "format": fmt}) + "\n")
                fh.flush()
                n += 1
            print(f"{name} {s['sid']} {n} calls {(time.time() - t0) / max(n, 1):.2f}s/call", flush=True)


if __name__ == "__main__":
    main()

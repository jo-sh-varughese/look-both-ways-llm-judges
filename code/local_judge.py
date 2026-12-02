"""Exact-probability pairwise judge built on a local open-weights chat model.

Instead of sampling a verdict, we read the next-token distribution after the
judge prompt and renormalise over the three verdict tokens {A, B, C(=tie)}.
This returns the judge's full verdict distribution for one presentation in a
single forward pass (the Rao-Blackwellised outcome used by RB-SSIT).
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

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


class LocalJudge:
    def __init__(self, name, threads=16, dtype=torch.float32):
        torch.set_num_threads(threads)
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
        self.model.eval()
        self.ids = {}
        for lab in "ABC":
            cands = set()
            for s in (lab, " " + lab):
                t = self.tok.encode(s, add_special_tokens=False)
                if len(t) == 1:
                    cands.add(t[0])
            self.ids[lab] = sorted(cands)

    def prompt(self, q, a, b):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": TEMPLATE.format(q=q, a=a, b=b)}]
        kw = {}
        if "qwen3" in self.name.lower():
            kw["enable_thinking"] = False
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    @torch.inference_mode()
    def verdict(self, q, a, b):
        """Return (pA, pB, pTie, mass) where mass is the total probability the
        model put on the verdict tokens before renormalisation."""
        enc = self.tok(self.prompt(q, a, b), return_tensors="pt", add_special_tokens=False)
        logits = self.model(**enc, logits_to_keep=1).logits[0, -1].float()
        p = torch.softmax(logits, -1)
        m = {k: float(p[v].sum()) for k, v in self.ids.items()}
        tot = sum(m.values())
        return m["A"] / tot, m["B"] / tot, m["C"] / tot, tot, enc["input_ids"].shape[1]

"""Arena-Hard v2.0 judgment files omit the judge prompt, so response lengths
come from the released model answers (the 'answer' field that the judge saw,
reasoning traces excluded).  Output: v2/data/ah/lengths_v2.0.jsonl"""
import json, os, requests, concurrent.futures as cf

API = "https://huggingface.co/api/datasets/lmarena-ai/arena-hard-auto/tree/main/data/arena-hard-v2.0/model_answer"
BASE = "https://huggingface.co/datasets/lmarena-ai/arena-hard-auto/resolve/main/data/arena-hard-v2.0/model_answer/"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "ah", "lengths_v2.0.jsonl")


def text_of(rec):
    for m in rec.get("messages", []):
        if m.get("role") == "assistant":
            c = m.get("content")
            return c.get("answer", "") if isinstance(c, dict) else (c or "")
    return ""


def fetch(fn):
    out = []
    with requests.get(BASE + fn, stream=True, timeout=600) as r:
        r.raise_for_status()
        for l in r.iter_lines():
            if l:
                x = json.loads(l)
                t = text_of(x)
                out.append({"model": x.get("model"), "file": fn[:-6], "uid": x["uid"],
                            "chars": len(t), "words": len(t.split())})
    return out


def main():
    files = [x["path"].split("/")[-1] for x in requests.get(API, timeout=60).json()]
    rows = []
    with cf.ThreadPoolExecutor(6) as ex:
        for res in ex.map(fetch, files):
            rows += res
    with open(OUT, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(files), "files", len(rows), "answers")


if __name__ == "__main__":
    main()

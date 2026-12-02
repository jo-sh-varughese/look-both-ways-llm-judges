"""Stream Arena-Hard-Auto judgments from the public HF dataset and keep a
compact record per (judge, model, question): the two swapped games' scores
and the exact text lengths of the Assistant A / Assistant B answers as the
judge saw them (parsed from the judge prompt itself, so slot assignment is
verified rather than assumed).

Output: v2/data/ah/compact_<version>_<judge>.jsonl
"""
import json, os, re, sys, requests, concurrent.futures as cf

BASE = "https://huggingface.co/datasets/lmarena-ai/arena-hard-auto"
API = "https://huggingface.co/api/datasets/lmarena-ai/arena-hard-auto/tree/main/data"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "ah")
JUDGES = [
    ("arena-hard-v0.1", "gpt-4-1106-preview"),
    ("arena-hard-v0.1", "claude-3-5-sonnet-20240620"),
    ("arena-hard-v0.1", "claude-3-opus-20240229"),
    ("arena-hard-v0.1", "gemini-1.5-pro-api-0514"),
    ("arena-hard-v0.1", "llama-3-70b-instruct"),
    ("arena-hard-v2.0", "gpt-4.1"),
    ("arena-hard-v2.0", "gemini-2.5"),
]

PAT_A = re.compile(r"<\|The Start of Assistant A's Answer\|>(.*?)<\|The End of Assistant A's Answer\|>", re.S)
PAT_B = re.compile(r"<\|The Start of Assistant B's Answer\|>(.*?)<\|The End of Assistant B's Answer\|>", re.S)


def nwords(s):
    return len(s.split())


def compact(rec):
    games = []
    for g in rec.get("games", []) or []:
        if g is None:
            games.append(None); continue
        up = g.get("user_prompt") or ""
        if isinstance(up, list):
            up = "\n".join(x.get("content", "") if isinstance(x, dict) else str(x) for x in up)
        a, b = PAT_A.search(up), PAT_B.search(up)
        games.append({
            "score": g.get("score"),
            "a_chars": len(a.group(1)) if a else None,
            "b_chars": len(b.group(1)) if b else None,
            "a_words": nwords(a.group(1)) if a else None,
            "b_words": nwords(b.group(1)) if b else None,
            "a_head": a.group(1).strip()[:60] if a else None,
            "b_head": b.group(1).strip()[:60] if b else None,
        })
    return {"uid": rec.get("uid") or rec.get("question_id"),
            "category": rec.get("category"), "judge": rec.get("judge"),
            "model": rec.get("model"), "baseline": rec.get("baseline"),
            "games": games}


def fetch(version, judge, fname):
    url = f"{BASE}/resolve/main/data/{version}/model_judgment/{judge}/{fname}"
    out = []
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                out.append(compact(json.loads(line)))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    for version, judge in JUDGES:
        dst = os.path.join(OUT, f"compact_{version}_{judge}.jsonl")
        if os.path.exists(dst):
            print("skip", dst); continue
        files = [x["path"].split("/")[-1] for x in
                 requests.get(f"{API}/{version}/model_judgment/{judge}", timeout=60).json()
                 if x["path"].endswith(".jsonl")]
        rows = []
        with cf.ThreadPoolExecutor(6) as ex:
            futs = {ex.submit(fetch, version, judge, f): f for f in files}
            for fu in cf.as_completed(futs):
                try:
                    rows += fu.result()
                except Exception as e:
                    print("FAIL", judge, futs[fu], e, file=sys.stderr)
        with open(dst + ".tmp", "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(dst + ".tmp", dst)
        print(judge, version, len(files), "files", len(rows), "records", flush=True)


if __name__ == "__main__":
    main()

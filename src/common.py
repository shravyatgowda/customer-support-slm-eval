import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = ('Reply with JSON only: {"intent": one of cancel_order, track_order, refund, '
          'change_address, "order_id": string}')

def load(split):
    return [json.loads(l) for l in open(ROOT / f"data/{split}.jsonl")]

def score(rows, outputs):
    valid = correct = 0
    for r, o in zip(rows, outputs):
        try:
            parsed = json.loads(o.strip())
        except json.JSONDecodeError:
            continue
        valid += 1
        correct += parsed == r["label"]
    return {"n": len(rows), "valid_json": valid / len(rows), "exact_match": correct / len(rows)}

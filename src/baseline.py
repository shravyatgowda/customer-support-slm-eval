"""Keyword baseline. Runs on CPU."""
import json, re
from common import ROOT, load, score
RULES = [("cancel_order", "cancel"), ("refund", "refund|money"),
         ("change_address", "address"), ("track_order", "where|track|shipped")]

def predict(text):
    intent = next((i for i, p in RULES if re.search(p, text.lower())), "unknown")
    order = re.search(r"OD\d+", text)
    return json.dumps({"intent": intent, "order_id": order.group() if order else ""})

rows = load("test")
result = score(rows, [predict(r["text"]) for r in rows])
(ROOT / "output").mkdir(exist_ok=True)
(ROOT / "output/baseline.json").write_text(json.dumps(result, indent=2))
print(result)

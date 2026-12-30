"""Synthetic tickets. Test wording is never used in training."""
import json, random, pathlib
root = pathlib.Path(__file__).resolve().parents[1] / "data"
root.mkdir(exist_ok=True)
rng = random.Random(3)
T = {"cancel_order": (["please cancel order {o}", "I want to cancel {o}", "stop order {o} before it ships"],
                      ["I changed my mind, do not send {o}", "call off purchase {o}"]),
     "track_order": (["where is order {o}", "track {o} for me", "has {o} shipped yet"],
                     ["any delivery update on {o}", "{o} still has not arrived"]),
     "refund": (["I want a refund for {o}", "refund {o} please", "return my money for order {o}"],
                ["credit the amount for {o} back", "when will I be reimbursed for {o}"]),
     "change_address": (["change the address for {o}", "wrong address on order {o}", "update shipping address of {o}"],
                        ["send {o} to my new flat instead", "I moved, redirect {o}"])}
for split, idx, n in (("train", 0, 200), ("test", 1, 25)):
    rows = []
    for intent, forms in T.items():
        for _ in range(n):
            o = f"OD{rng.randint(10000, 99999)}"
            rows.append({"text": rng.choice(forms[idx]).format(o=o), "label": {"intent": intent, "order_id": o}})
    rng.shuffle(rows)
    (root / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

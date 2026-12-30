"""Usage: python src/evaluate.py base|tuned   (needs a GPU)"""
import json, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import ROOT, BASE, SYSTEM, load, score

mode = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto")
if mode == "tuned":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(ROOT / "checkpoints/adapter"))
rows, outputs, start = load("test"), [], time.time()
for r in rows:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["text"]}]
    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                        return_dict=True).to(model.device)
    out = model.generate(**ids, max_new_tokens=60, do_sample=False)
    outputs.append(tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
result = score(rows, outputs) | {"avg_ms": 1000 * (time.time() - start) / len(rows)}
(ROOT / "output").mkdir(exist_ok=True)
(ROOT / f"output/{mode}.json").write_text(json.dumps(result, indent=2))
print(result)

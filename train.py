"""QLoRA training. Needs a GPU (for example a free Colab T4)."""
import json, torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer
from common import ROOT, BASE, SYSTEM, load

data = Dataset.from_list([{
    "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["text"]}],
    "completion": [{"role": "assistant", "content": json.dumps(r["label"])}]} for r in load("train")])
tokenizer = AutoTokenizer.from_pretrained(BASE)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=quant, device_map="auto", dtype=torch.float32)
trainer = SFTTrainer(
    model=model, train_dataset=data, processing_class=tokenizer,
    peft_config=LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM"),
    args=SFTConfig(output_dir=str(ROOT / "checkpoints"), num_train_epochs=2,
                   per_device_train_batch_size=4, logging_steps=10, bf16=False, fp16=False))
trainer.train()
trainer.save_model(str(ROOT / "checkpoints/adapter"))

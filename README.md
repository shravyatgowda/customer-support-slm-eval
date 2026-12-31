# Support ticket intent extraction

Fine-tunes Qwen2.5-1.5B-Instruct with QLoRA to return intent and order ID as JSON.
Test tickets use wording that never appears in training. The data is synthetic.

## Run

    pip install -r requirements.txt
    python src/make_data.py
    python src/baseline.py
    python src/evaluate.py base     # GPU
    python src/train.py             # GPU
    python src/evaluate.py tuned    # GPU

## Results

| Model | Valid JSON | Exact match |
|---|---|---|
| Keyword baseline | 100% | 0% |
| Base model | 44% | 44% |
| QLoRA fine-tuned | 100% | 100% |

The keyword rules fail on unseen wording by design of the split.

Built with AI assistance. Run on a Colab T4. Small synthetic test with 4 intents. Hard test: 100 messy tickets, mostly drafted with AI assistance.

## Hard test (100 messy tickets)

| Model | Model alone | With validator |
|---|---|---|
| Base | 19% | 34% |
| QLoRA fine-tuned | 66% | 92% |

26 of the 34 fine-tuned misses were only the order ID. The validator was designed after seeing these errors, so 92% needs checking on new tickets.

To reproduce, after training:

```
sed -i 's/load("test")/load("hard_test")/; s/{mode}.json/{mode}_hard.json/' src/evaluate.py
sed -i '/^result = score/i (ROOT / f"output/{mode}_hard_replies.json").write_text(json.dumps(outputs, indent=1))' src/evaluate.py
python src/evaluate.py base
python src/evaluate.py tuned
python src/validate.py
```

## Comparison with Gemini 3.5 Flash-Lite (same 100 tickets)

| Model | Model alone | With validator | Time per ticket |
|---|---|---|---|
| Fine-tuned Qwen (T4) | 66% | 92% | 0.84 s |
| Gemini API | 67% | 100% | 1.47 s |

Gemini was run with JSON output mode. Its time includes the network call. The small model did not beat the API on accuracy. GPU cost was not measured, so no cost advantage is claimed.

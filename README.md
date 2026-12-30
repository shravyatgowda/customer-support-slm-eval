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
| Base model | not run | not run |
| QLoRA fine-tuned | not run | not run |

The keyword rules fail on unseen wording by design of the split.

Built with AI assistance. The GPU scripts have only been syntax-checked.

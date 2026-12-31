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

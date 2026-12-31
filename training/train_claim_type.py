"""Fine-tunes DistilBERT on SYNTHETIC claims, one seed per run. Never reads the test claims.

Run: uv run --env-file .env python -m training.train_claim_type SEED [CPU threads]

The number of passes is fixed in advance. Validation is scored after each pass for information,
but the last pass is always the one kept, so validation does not pick the stopping point.
"""

import hashlib
import json
import sys
import time

import torch
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from adrian.datasets.claims import Split, load
from adrian.datasets.sources import download, load_sources
from adrian.datasets.splits import is_hinglish
from adrian.datasets.synthetic import EVAL_FILE, load_eval
from adrian.models.claim_type import load_templates
from adrian.models.fine_tuned import LABELS, MAX_TOKENS
from adrian.settings import ROOT, models_dir

PASSES, BATCH, RATE = 4, 16, 3e-5


def training_claims() -> list[tuple[str, str]]:
    """English only: Llama's claims where both labels agree, plus the Phase 0 English patterns."""
    written = load(EVAL_FILE.with_name("claims_train.jsonl"))
    agreed = [(r.text, str(r.label)) for r in written if r.label == r.second_label]
    agreed = [(text, label) for text, label in agreed if not is_hinglish(text)]
    return agreed + list(zip(*load_templates(languages=("en",)), strict=True))


def main() -> None:
    seed, threads = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 6
    torch.set_num_threads(threads)
    set_seed(seed)
    base = models_dir() / "distilbert"
    for item in load_sources(ROOT / "data" / "models.yaml")["distilbert"].files:
        download(base, item)  # 268 MB the first time; only checked after that

    rows = training_claims()
    held = [r for r in load_eval() if r.split is Split.SYNTHETIC_VALIDATION]
    truth = [str(r.label) for r in held]
    tokens = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base,
        local_files_only=True,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)},
    )

    def encode(texts):
        return tokens(
            list(texts), truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
        )

    steps = PASSES * -(-len(rows) // BATCH)
    optimiser = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimiser, steps // 10, steps)
    start, history = time.time(), []
    for number in range(1, PASSES + 1):
        model.train()
        total = 0.0
        for picked in torch.randperm(len(rows)).split(BATCH):
            texts, labels = zip(*(rows[i] for i in picked), strict=True)
            goal = torch.tensor([LABELS.index(label) for label in labels])
            loss = model(**encode(texts), labels=goal).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad()
            total += loss.item() * len(picked)
        model.eval()
        with torch.inference_mode():
            best = model(**encode([r.text for r in held])).logits.argmax(-1)
        score = f1_score(truth, [LABELS[i] for i in best], average="macro")
        history.append({"loss": round(total / len(rows), 4), "validation_macro_f1": score})
        print(f"seed {seed} pass {number}: {history[-1]} {time.time() - start:.0f}s", flush=True)

    out = models_dir() / "claim-type" / f"seed-{seed}"
    model.save_pretrained(out)
    tokens.save_pretrained(out)
    card = {
        "seed": seed,
        "passes": PASSES,
        "batch": BATCH,
        "learning_rate": RATE,
        "training_claims": len(rows),
        "training_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "data": "SYNTHETIC",
        "history": history,
    }
    (out / "training.json").write_text(json.dumps(card, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

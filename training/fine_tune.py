"""The training loop shared by ADRIAN's fine-tuned classifiers.

The number of passes is fixed in advance. Held-out data is scored after each pass for information,
but the last pass is always the one kept, so held-out data does not pick the stopping point.
"""

import hashlib
import json
import time

import torch
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from adrian.datasets.sources import download, load_sources
from adrian.models.fine_tuned import MAX_TOKENS
from adrian.settings import ROOT, models_dir
from training.track import track

RATE = 3e-5
Rows = list[tuple[str, str]]


def fine_tune(
    rows: Rows,
    held: Rows,
    labels: tuple[str, ...],
    name: str,
    *,
    seed,
    threads,
    passes,
    batch,
    data,
) -> None:
    torch.set_num_threads(threads)
    set_seed(seed)
    base = models_dir() / "distilbert"
    for item in load_sources(ROOT / "data" / "models.yaml")["distilbert"].files:
        download(base, item)  # 268 MB the first time; only checked after that
    tokens = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base,
        local_files_only=True,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
    )

    def encode(texts):
        return tokens(
            list(texts), truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
        )

    steps = passes * -(-len(rows) // batch)
    optimiser = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimiser, steps // 10, steps)
    start, done, history = time.time(), 0, []
    for number in range(1, passes + 1):
        model.train()
        total = 0.0
        for picked in torch.randperm(len(rows)).split(batch):
            texts, names = zip(*(rows[i] for i in picked), strict=True)
            goal = torch.tensor([labels.index(name) for name in names])
            loss = model(**encode(texts), labels=goal).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad()
            total += loss.item() * len(picked)
            done += 1
            if done % 100 == 0:
                print(f"step {done} of {steps}, {time.time() - start:.0f}s", flush=True)
        model.eval()
        best = []
        with torch.inference_mode():
            for i in range(0, len(held), 64):
                part = [text for text, _ in held[i : i + 64]]
                best += model(**encode(part)).logits.argmax(-1).tolist()
        score = f1_score([label for _, label in held], [labels[i] for i in best], average="macro")
        history.append({"loss": round(total / len(rows), 4), "held_out_macro_f1": score})
        print(f"seed {seed} pass {number}: {history[-1]} {time.time() - start:.0f}s", flush=True)

    out = models_dir() / name / f"seed-{seed}"
    model.save_pretrained(out)
    tokens.save_pretrained(out)
    card = {
        "seed": seed,
        "passes": passes,
        "batch": batch,
        "learning_rate": RATE,
        "training_rows": len(rows),
        "training_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "data": data,
        "history": history,
    }
    (out / "training.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    facts = {k: v for k, v in card.items() if k != "history"}
    track(f"distilbert-{name}", facts, history[-1], out / "model.safetensors")

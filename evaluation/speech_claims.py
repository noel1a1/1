"""How often do speech errors change the claim type? SYNTHETIC claims in SYNTHETIC voices.

Windows only (uses its built-in voices). Reports typed against spoken on the same claims.
Run: uv run --env-file .env python evaluation/speech_claims.py
"""

import random
import subprocess

import numpy as np

from adrian.bootstrap import claim_classifier
from adrian.datasets.claims import English, Split
from adrian.datasets.sources import datasets_dir
from adrian.datasets.synthetic import load_eval
from adrian.metrics import error_rate, interval, word_errors
from adrian.models.speech import WhisperSpeech
from adrian.settings import ROOT, load_company

VOICES = {English.INDIAN: ["Heera", "Ravi"], English.OTHER: ["Zira", "Mark", "Susan", "George"]}
PER_ENGLISH = 60

test = [r for r in load_eval() if r.split is Split.SYNTHETIC_TEST]
rng, jobs = random.Random(0), []  # noqa: S311
for english, voices in VOICES.items():
    group = rng.sample([r for r in test if r.english is english], PER_ENGLISH)
    jobs += [(record, voices[i % len(voices)]) for i, record in enumerate(group)]

folder = datasets_dir().parent / "spoken_claims"
if any(not (folder / f"{r.claim_id}.wav").exists() for r, _ in jobs):
    folder.mkdir(parents=True, exist_ok=True)
    listing = folder / "list.tsv"
    listing.write_text("\n".join(f"{r.claim_id}\t{v}\t{r.text}" for r, v in jobs), encoding="utf-8")
    script = ROOT / "training" / "speak_claims.ps1"
    command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    subprocess.run([*command, str(listing), str(folder)], check=True)  # noqa: S603

company = load_company()
limit = company.thresholds.claim_type_confidence
ears, model, rows = WhisperSpeech(), claim_classifier(company), []
model.predict("My mug arrived broken")  # loads Llama before anything is counted
for record, _ in jobs:
    heard = ears.transcribe((folder / f"{record.claim_id}.wav").read_bytes())
    typed, spoken = model.predict(record.text), model.predict(heard.text)
    rows.append((record, word_errors(record.text, heard.text), typed, spoken))
    if typed[0] != spoken[0] or (typed[1] >= limit) != (spoken[1] >= limit):
        print(f"{typed[0]} {typed[1]:.2f} -> {spoken[0]} {spoken[1]:.2f} (truth {record.label})")
        print(f"  typed {record.text}\n  heard {heard.text}")

for english in English:
    part = [r for r in rows if r[0].english is english]
    rate, low, high = error_rate([r[1] for r in part])
    changed = np.array([r[2][0] != r[3][0] for r in part])
    c_low, c_high = interval(lambda i, c=changed: c[i].mean(), len(part))
    print(f"SYNTHETIC {english} voices, n={len(part)}")
    print(f"  word error rate {rate:.1%} (95% {low:.1%} to {high:.1%})")
    print(
        f"  claim type changed {changed.sum()} ({changed.mean():.0%}, {c_low:.0%} to {c_high:.0%})"
    )
    for name, at in (("typed", 2), ("spoken", 3)):
        sure = [r for r in part if r[at][1] >= limit]
        right = sum(r[at][0] == r[0].label for r in sure)
        print(f"  {name}: sure about {len(sure)}, right {right}")

"""How often do speech errors change the claim type? SYNTHETIC claims in SYNTHETIC voices.

Windows only (uses its built-in voices). Reports typed against spoken on the same claims.
Run: uv run --env-file .env python evaluation/speech_claims.py
"""

import random
import subprocess

import numpy as np

from adrian.datasets.claims import English, Split
from adrian.datasets.sources import datasets_dir
from adrian.datasets.synthetic import load_eval
from adrian.metrics import error_rate, interval, word_errors
from adrian.models.claim_type import TfidfClassifier
from adrian.models.speech import WhisperSpeech
from adrian.settings import ROOT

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

ears, model, rows = WhisperSpeech(), TfidfClassifier(), []
for record, voice in jobs:
    heard = ears.transcribe((folder / f"{record.claim_id}.wav").read_bytes())
    typed, spoken = model.predict(record.text)[0], model.predict(heard.text)[0]
    rows.append((record, voice, word_errors(record.text, heard.text), typed, spoken))
    if typed != spoken:
        print(f"{typed} -> {spoken} (truth {record.label})")
        print(f"  typed {record.text}\n  heard {heard.text}")

for english in English:
    part = [r for r in rows if r[0].english is english]
    rate, low, high = error_rate([r[2] for r in part])
    changed = np.array([r[3] != r[4] for r in part])
    c_low, c_high = interval(lambda i, c=changed: c[i].mean(), len(part))
    print(f"SYNTHETIC {english} voices, n={len(part)}")
    print(f"  word error rate {rate:.1%} (95% {low:.1%} to {high:.1%})")
    print(
        f"  claim type changed {changed.sum()} ({changed.mean():.0%}, {c_low:.0%} to {c_high:.0%})"
    )
    print(f"  right when typed {sum(r[3] == r[0].label for r in part)}, ", end="")
    print(f"when spoken {sum(r[4] == r[0].label for r in part)}")

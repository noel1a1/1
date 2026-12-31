"""Llama's claim types, kept on disk because asking takes minutes. Delete the file to ask again."""

import json

import numpy as np

from adrian.settings import data_dir
from training.generate_claims import judge


def llama_answers(name: str, texts: list[str]) -> np.ndarray:
    path = data_dir() / f"llama_{name}.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if set(known) != set(texts):
        known = {text: str(judge(text) or "no answer") for text in texts}
        path.write_text(json.dumps(known), encoding="utf-8")
    return np.array([known[text] for text in texts])

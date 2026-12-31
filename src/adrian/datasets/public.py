"""Reads the downloaded public datasets into simple rows, with personal details masked."""

import csv
import io
import json
import re
import zipfile
from pathlib import Path

from adrian.privacy.redact import redact

_SENTIMIX = "Semeval_2020_task9_data/Hinglish/"
_LINK = re.compile(r"https?(?:\s+(?:[:/.]+|t|co|tco)(?!\w))*(?:\s+\w+)?")
_USER = re.compile(r"@\s*\w+(?:\s+_+(?:\s+\w+)?)*")


def mask_tweet(text: str) -> str:
    """Tweets carry real usernames. Masking may also remove a neighbouring word, never less."""
    return redact(_USER.sub("[user]", _LINK.sub("[link]", text)))


def _mend(token: str) -> str:
    """The test file was encoded as UTF-8 twice, which garbles emojis and other scripts."""
    raw = bytearray()
    for char in token:
        try:
            raw += char.encode("cp1252")
        except UnicodeEncodeError:
            if ord(char) > 255:
                return token
            raw.append(ord(char))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return token


def _tweets(raw: str, mend: bool = False) -> dict[str, tuple[str, str | None]]:
    """uid -> (masked text, label). A new tweet starts at each 'meta' line."""
    tweets, uid, label, words = {}, None, None, []
    for line in [*raw.replace("\r", "").split("\n"), "meta\tend"]:
        cells = line.split("\t")
        if cells[0] == "meta" and len(cells) > 1:
            if uid is not None:
                tweets[uid] = (mask_tweet(" ".join(words)), label)
            uid, label, words = cells[1], cells[2] if len(cells) > 2 else None, []
        elif cells[0].strip():
            words.append(_mend(cells[0]) if mend else cells[0])
    return tweets


def sentimix(folder: Path) -> dict[str, list[tuple[str, str]]]:
    """split -> (text, sentiment). Splits are the organisers' own."""
    with zipfile.ZipFile(folder / "sentimix" / "sentimix.zip") as archive:

        def read(name: str) -> str:
            return archive.read(_SENTIMIX + name).decode("utf-8")

        train = _tweets(read("Hinglish_train_14k_split_conll.txt"))
        validation = _tweets(read("Hinglish_dev_3k_split_conll.txt"))
        unlabelled = _tweets(read("Hinglish_test_unalbelled_conll_updated.txt"), mend=True)
        answers = dict(csv.reader(io.StringIO(read("Hinglish_test_labels.txt"))))
    return {
        "train": [(text, label) for text, label in train.values() if label],
        "validation": [(text, label) for text, label in validation.values() if label],
        "test": [(text, answers[uid]) for uid, (text, _) in unlabelled.items() if uid in answers],
    }


def bitext(folder: Path) -> list[tuple[str, str]]:
    """(message, intent). SYNTHETIC: for training only."""
    with (folder / "bitext" / "bitext.csv").open(encoding="utf-8", newline="") as handle:
        return [(row["instruction"], row["intent"]) for row in csv.DictReader(handle)]


def dynasent(folder: Path) -> dict[str, list[tuple[str, str]]]:
    """split -> (sentence, sentiment). Sentences whose raters did not agree are left out."""
    rows = {"train": [], "dev": [], "test": []}
    with zipfile.ZipFile(folder / "dynasent" / "dynasent.zip") as archive:
        for name in sorted(archive.namelist()):
            match = re.fullmatch(r"dynasent-v1\.1/dynasent-v1\.1-round0\d-\w+-(\w+)\.jsonl", name)
            if not match:
                continue
            for line in archive.read(name).decode("utf-8").splitlines():
                row = json.loads(line)
                if row["gold_label"] in ("positive", "negative", "neutral"):
                    rows[match[1]].append((redact(row["sentence"]), row["gold_label"]))
    return rows

"""Word error rate of Whisper on real US English speech (FLEURS test).

Run: uv run --env-file .env python evaluation/speech_english.py [clips]
"""

import csv
import random
import sys
import tarfile
import time

from adrian.datasets.sources import datasets_dir
from adrian.metrics import error_rate, word_errors
from adrian.models.speech import WhisperSpeech

folder = datasets_dir() / "fleurs_english"
with (folder / "test.tsv").open(encoding="utf-8") as handle:
    rows = list(csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
random.Random(0).shuffle(rows)  # noqa: S311
one_each = {row[0]: row for row in rows}  # one clip per sentence, so clips are independent
chosen = {row[1]: row for row in list(one_each.values())[: int(sys.argv[1])]}

model, pairs, seconds, audio, languages = WhisperSpeech(), [], 0.0, 0.0, []
with tarfile.open(folder / "test.tar.gz", "r|gz") as archive:
    for member in archive:
        row = chosen.get(member.name.rsplit("/", 1)[-1])
        if not row:
            continue
        sound = archive.extractfile(member).read()
        start = time.perf_counter()
        heard = model.transcribe(sound)
        seconds += time.perf_counter() - start
        audio += int(row[5]) / 16000
        languages.append(heard.language)
        pairs.append(word_errors(row[3], heard.text))
        if len(pairs) <= 5:
            print(f"  said  {row[3]}\n  heard {heard.text}")
rate, low, high = error_rate(pairs)
print(f"REAL, US English, read speech: n={len(pairs)} clips, {sum(n for _, n in pairs)} words")
print(f"word error rate {rate:.1%} (95% {low:.1%} to {high:.1%})")
print(f"taken for another language: {sum(x != 'en' for x in languages)}")
print(f"speed: {audio / seconds:.1f} seconds of audio per second")

"""Prints the measured facts behind docs/DATA_REPORT.md.

Run: uv run --env-file .env python evaluation/data_report.py
"""

import csv
import json
import tarfile
from collections import Counter

import pyarrow.parquet as parquet

from adrian.datasets.public import bitext, sentimix
from adrian.datasets.sources import datasets_dir
from adrian.datasets.splits import _plain, has_copy_in

folder = datasets_dir()


def shares(items) -> str:
    counts = Counter(items)
    total = sum(counts.values())
    return ", ".join(f"{name} {n} ({n / total:.0%})" for name, n in counts.most_common(8))


def report_sentimix():
    data = sentimix(folder)
    for split, rows in data.items():
        print(f"  {split}: {len(rows)}; {shares(label for _, label in rows)}")

    train, validation, test = ([text for text, _ in data[k]] for k in data)
    copied = has_copy_in(validation + test, train)
    print(f"  with a near-copy in training: validation {copied[: len(validation)].sum()}, ", end="")
    print(f"test {copied[len(validation) :].sum()}")
    print(f"  training tweets to leave out: {has_copy_in(train, validation + test).sum()}")


def report_bitext():
    rows = bitext(folder)
    print(f"  {len(rows)} messages, {len({_plain(t) for t, _ in rows})} distinct, SYNTHETIC")
    print(f"  {len({intent for _, intent in rows})} intents")


def report_fleurs():
    for split in ("dev", "test"):
        with (folder / "fleurs_hindi" / f"{split}.tsv").open(encoding="utf-8") as handle:
            rows = list(csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
        minutes = sum(int(row[5]) for row in rows) / 16000 / 60
        sentences = len({row[0] for row in rows})
        print(f"  {split}: {len(rows)} clips, {sentences} sentences, {minutes:.0f} min; ", end="")
        print(shares(row[6] for row in rows))


def report_mucs():
    segments, words = [], 0
    with tarfile.open(folder / "mucs_hinglish" / "hindi_english_test.tar.gz", "r|gz") as archive:
        recordings = 0
        for member in archive:
            name = member.name.rsplit("/", 1)[-1]
            recordings += name.endswith(".wav")
            if name == "segments":
                lines = archive.extractfile(member).read().decode("utf-8").splitlines()
                segments = [line.split() for line in lines if line.strip()]
            elif name == "text":
                text = archive.extractfile(member).read().decode("utf-8")
                words = sum(len(line.split()) - 1 for line in text.splitlines() if line.strip())
    hours = sum(float(s[3]) - float(s[2]) for s in segments) / 3600
    print(
        f"  test: {len(segments)} clips from {recordings} recordings, {hours:.1f} h, {words} words"
    )


def report_products():
    files = sorted((folder / "amazon_berkeley_objects").glob("listings-*.parquet"))
    columns = ["item_id", "country", "product_type", "main_image_id"]
    rows = [row for file in files for row in parquet.read_table(file, columns=columns).to_pylist()]
    print(f"  {len(rows)} listings, {len({r['item_id'] for r in rows})} distinct items")
    print(f"  with a main photo: {sum(bool(r['main_image_id']) for r in rows)}")
    print(f"  country: {shares(r['country'] for r in rows)}")
    print(f"  type: {shares(r['product_type'] for r in rows)}")
    images = (folder / "amazon_berkeley_objects").glob("images_small-*.parquet")
    print(f"  images: {sum(parquet.ParquetFile(file).metadata.num_rows for file in images)}")


def report_bills():
    table = parquet.read_table(folder / "cord" / "test.parquet", columns=["ground_truth"])
    truths = [json.loads(row)["gt_parse"] for row in table["ground_truth"].to_pylist()]
    totals = sum("total_price" in (t.get("total") or {}) for t in truths)
    print(f"  {len(truths)} bills, {totals} with a marked total")


for title, report in {
    "SentiMix Hinglish": report_sentimix,
    "Bitext": report_bitext,
    "FLEURS Hindi": report_fleurs,
    "MUCS 2021 Hinglish": report_mucs,
    "Amazon Berkeley Objects": report_products,
    "CORD v2": report_bills,
}.items():
    print(title)
    try:
        report()
    except FileNotFoundError as missing:
        print(f"  NOT DOWNLOADED: {missing.filename}")

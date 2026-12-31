"""Reading the total from REAL photographed bills (CORD, Indonesian receipts).

uv run --env-file .env python -m evaluation.bills development   # 40 bills, for writing rules
uv run --env-file .env python -m evaluation.bills test          # the other bills, report once
"""

import hashlib
import io
import json
import random
import sys
import time

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.stats import binomtest

from adrian.datasets.sources import datasets_dir
from adrian.models.bill import RapidBillReader, find_total, rows, to_paise


def draw_bill(seed):
    """An invented Indian bill, slightly turned, blurred and re-saved like a phone photo."""
    rng = random.Random(seed)  # noqa: S311
    font = ImageFont.truetype(rng.choice(["arial.ttf", "cour.ttf", "calibri.ttf"]), 26)
    sign = rng.choice(["₹", "₹ ", "Rs. ", "Rs ", "INR ", ""])
    prices = [rng.choice([49, 99, 199, 249, 499, 1299, 2450]) for _ in range(rng.randint(1, 4))]
    tax = round(sum(prices) * 0.18)
    total = sum(prices) + tax
    name = rng.choice(["Total", "Grand Total", "Amount Payable", "TOTAL", "Net Amount"])
    ending = rng.choice(["", ".00"])
    lines = [("DemoKart (fictional)", ""), (f"Order DK-{rng.randint(1000, 9999)}", "")]
    lines += [(f"Item {i + 1}", f"{p:,}{ending}") for i, p in enumerate(prices)]
    lines += [("Subtotal", f"{sum(prices):,}{ending}"), ("GST 18%", f"{tax:,}{ending}")]
    lines += [(name, f"{sign}{total:,}{ending}")]
    page = Image.new("RGB", (560, 60 + 44 * len(lines)), "white")
    draw = ImageDraw.Draw(page)
    for i, (left, end) in enumerate(lines):
        draw.text((30, 30 + 44 * i), left, "black", font)
        draw.text((350, 30 + 44 * i), end, "black", font)
    page = page.rotate(rng.uniform(-2, 2), expand=True, fillcolor=(235, 235, 235))
    page = page.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1)))
    out = io.BytesIO()
    page.save(out, "JPEG", quality=70)
    return f"{seed:08}", out.getvalue(), total * 100


part = sys.argv[1]
if part not in ("development", "test", "indian"):
    sys.exit("say development, test or indian")
table = pq.read_table(datasets_dir() / "cord" / "test.parquet").to_pylist()
bills = []
for row in table:
    total = json.loads(row["ground_truth"])["gt_parse"].get("total", {}).get("total_price")
    total = total[-1] if isinstance(total, list) else total
    if total and to_paise(total):
        name = hashlib.sha256(row["image"]["bytes"]).hexdigest()
        bills.append((name, row["image"]["bytes"], to_paise(total)))
bills.sort()
bills = bills[:40] if part == "development" else bills[40:]

if part == "indian":
    bills = [draw_bill(seed) for seed in range(60)]

reader, right, silent, wrong, seconds = RapidBillReader(), 0, 0, 0, 0.0
for name, data, truth in bills:
    start = time.perf_counter()
    pieces = reader.pieces(Image.open(io.BytesIO(data)))
    seconds += time.perf_counter() - start
    said = find_total(pieces)
    right += said == truth
    silent += said is None
    wrong += said is not None and said != truth
    if said != truth and part != "test":
        print(f"\n{name[:8]} truth {truth / 100} said {said and said / 100}")
        print("\n".join("   " + " | ".join(p.text for p in row) for row in rows(pieces)[-12:]))
kind = "SYNTHETIC" if part == "indian" else "REAL"
print(f"\n{kind} bills, {part}, n={len(bills)}, {seconds / len(bills):.1f}s each")
for name, count in (("right", right), ("no total found", silent), ("WRONG total", wrong)):
    low, high = binomtest(count, len(bills)).proportion_ci()
    print(f"  {name:15} {count:3} = {count / len(bills):.0%} (95% {low:.0%} to {high:.0%})")

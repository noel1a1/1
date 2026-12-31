# Phase 3: Photos, bills and risk

Status: **finished 1 January 2027, waiting for the owner's approval.** One gap is left open: no photo of real damage has been tested (owner's decision to go on without them).

## Goal

Judge damage, item match and reused photos with measured error rates, read bills, and score claim risk. False approvals are reported separately from false rejections.

## Steps

| # | Step | How it is judged | Needs |
|---|---|---|---|
| 1 | Reused photos, including edited copies | Copies caught at 1% false flags, 1,000 earlier photos | OpenCV |
| 2 | Item match: zero-shot CLIP, then adapted | Real catalogue photos, split by product | Product index |
| 3 | Damage: zero-shot CLIP, then adapted | The owner's own photos, split by item | Photos |
| 4 | Bill reading. A mismatch causes a question or a person, never a payout | 100 real bills (CORD) | RapidOCR |
| 5 | Claim risk with XGBoost, explained with SHAP | Precision, recall, calibration | XGBoost, SHAP |
| 6 | Choose thresholds on validation, then report the whole photo path | False approvals first | Steps 1 to 3 |

## Approved and installed

OpenCV, RapidOCR and XGBoost (all Apache 2.0) and the Amazon photo index (CC BY 4.0).

**SHAP was approved but then removed.** XGBoost calculates exact SHAP values for its own trees, so the extra library added nothing. Each score still comes with its SHAP reasons.

**Correction to Phase 1:** the Hugging Face copy of Amazon Berkeley Objects leaves out the file that links photos to listings. None of the 398,212 photos can be matched to a product without it. Amazon publishes it separately.

## Damage photos

| Source | Verdict |
|---|---|
| **The owner's own photos** | **Recommended.** Phone photos of ordinary items, as customers would send, with no licence limits. See `docs/collection/DAMAGE_PHOTOS.md` |
| Kaputt sample (526 MB) | Not recommended. Its terms allow only education and research, and clause 9 makes the person who accepts them cover Amazon's legal costs for claims linked to their use. A model trained on it could not safely go in the demo |
| Wikimedia Commons | Weak. About 720 photos counted in a partial listing. The ones viewed were mostly museum pottery, broken windows and accidents |
| VisA (1.9 GB, CC BY 4.0) | Weak. Circuit boards, candles and snacks |
| Roboflow sets | Origin of the images not established |

## Results so far

### Damage: only false alarms are measured

Undamaged goods should never be paid out. 3,011 real catalogue photos from the test products, run once. "Passes" means damage scored 0.80 or more **and** the item was accepted.

| The photo shows | Damage seen | **Passes both checks (false approval)** |
|---|---|---|
| The right item, undamaged | 0.4% (0.2 to 0.7) | **0.3% (8 photos, 0.1 to 0.5)** |
| Another item of the same type, undamaged | 0.4% (0.2 to 0.7) | 1 photo (0 to 0.2%) |
| Another type of product, undamaged | 0.5% (0.3 to 0.8) | 0 photos (0 to 0.1%) |

- Rule set beforehand: at most 1% of undamaged photos may score as damaged, and the limit may rise from 0.80 but not fall. On validation 0.80 passed 0.4%, so it stayed.
- **False rejections are not measured.** Nobody knows how much real damage this check misses. If it misses a lot, honest customers are asked for more photos and then reach a person; they are not refused.
- The model is zero-shot CLIP, not fine-tuned. Fine-tuning needs damage photos.
- The photos are clean shop pictures, assumed undamaged. Messy phone photos could raise more false alarms.
- The copy, bill, risk and photo-quality checks are not part of these figures.

### Reused photos

**The rule set beforehand was: catch the most copies while flagging at most 1% of innocent photos. No method met it.**

| Method | Data | Edited copies caught | Innocent photos flagged |
|---|---|---|---|
| Perceptual hash (rejected) | validation | 31% of 1,800 | 0.8% of 1,000 |
| CLIP similarity (rejected) | validation | 17% of 1,800 | 0.8% of 1,000 |
| Details lined up, score 0.90 (in the app) | validation | 85% of 900 | 6.5% of 800 |
| Details lined up, score 0.90 (in the app) | test, run once | 84% of 900 | 6.0% of 800 (95% 4.5 to 7.9) |

- The first two rows used easier innocent photos: other products only. The last two also include a second photo of a product already on file, so the rows are not directly comparable.
- Even at a score of 0.99, 1.6% of innocent validation photos were flagged. The 0.90 was a provisional setting, **not** chosen by the rule.
- The false flags viewed on validation were near-identical studio shots: the same jar with another label, or the same clock with another face. Customers' phone photos should differ more, but that is not measured.
- A flag never refuses anyone. It sends the claim to a person, with neutral wording.

By edit, on the test photos (100 each): mirrored 100, cropped by 10% 99, saved again 98, half size 97, cropped by 25% 97, turned 96, cropped with brightness and saving 82, brighter 78, **banner over a corner 11**.

### Item match

Each product's second photo plays the customer's photo. Rule set beforehand: accept the most right photos while accepting at most 1% of photos of another type of product. Test photos, run once, 3,011 products of 109 types:

| Method | Right item accepted | Another type accepted (wrong) | Different item, same type accepted (wrong) |
|---|---|---|---|
| Photo against words, 0.60 (in the app until 1 January 2027) | 65.0% | 2.7% | 65.5% |
| Photo against words, 0.9318 | 52.8% (51.0 to 54.6) | 0.8% (0.5 to 1.2) | 53.2% (51.4 to 55.0) |
| Against the shop's catalogue photo, zero-shot CLIP | 72.2% (70.6 to 73.8) | 0.8% (0.5 to 1.1) | 25.2% (23.6 to 26.8) |
| **Against the catalogue photo, with a trained layer (in the app)** | **92.2% (91.1 to 93.1)** | **0.9% (0.6 to 1.3)** | **34.5% (32.8 to 36.3)** |

- **The trained layer is in the app since 1 January 2027** (owner's decision). It replaced the words, which could not tell one mug from another. Saving it and converting its similarity to a 0 to 1 score changed no result; the limit on that scale is 0.8216.
- It accepts far more right photos, but also more look-alikes than plain CLIP (34.5% against 25.2%). **About one in three photos of a different item of the same type still passes.**
- Five of the six demo products have a catalogue photo (`data/demo/catalogue.yaml`). The dataset has no smartphone, so smartphone claims go to a person.
- Small check on the demo products' own spare photos: 23 of 25 accepted, and 2 of 100 wrong pairings accepted (both a white plate taken for the glass bottle). The bottle was one of the validation products, so this is not independent evidence.
- The owner's real earbuds case is a different model from the demo one, and is now rejected as the wrong item (scores 0.22 and 0.14).
- These are catalogue photos of undamaged goods. Phone photos of broken items will probably match less well.
- The words were judged with the dataset's own type names, some of them odd ("biss"), which may understate it.

### Bill totals

| Bills | Right | No total found | Wrong total |
|---|---|---|---|
| Real, development (n=40, rules written on these) | 82% (67 to 93) | 15% | 2% |
| **Real, held back (n=55, run once)** | **73% (59 to 84)** | **25% (15 to 39)** | **2% (0 to 10)** |
| SYNTHETIC Indian bills (n=60, rules adjusted on these) | 100% (94 to 100) | 0% | 0% |

- An unreadable bill leads to a question. A different total sends the claim to a person. A matching bill changes nothing, and the amount always comes from the order.
- The picture of the bill is not stored, only its total.
- The Indian bills are clean drawings, so 100% there says little about real ones.
- A bill that covers several orders, or adds delivery charges, will not match and will go to a person.

### Claim risk: INVENTED data only

10,000 invented test claims, 527 of them labelled as abuse. The threshold was chosen on separate validation claims: at most 3% of honest claims sent to a person.

| Model | Abuse sent to a person | Honest sent to a person | Flags that are right |
|---|---|---|---|
| Past claims only | 20% (16 to 23) | 2.2% | 33% |
| Logistic regression | 57% (53 to 61) | 3.2% | 50% |
| **XGBoost** | **66% (61 to 70)** | **3.0%** | **55%** |

- Calibration: claims given a 50 to 100% score averaged 80%, and 82% were abuse. Brier score 0.027, against 0.050 for always guessing the average.
- **We wrote the patterns it learned, so this shows that the method works, not that it catches real fraud.**
- The first version counted the current claim in the customer's history, so a new customer looked like someone who claims on every order. The recipe was corrected and both sets were invented again, which makes these numbers the second attempt.
- Honest first orders are still held back more often: 4.4% of 1,428.
- The score never sees mood, wording, language or voice. A low score never helps a claim, and a missing score blocks a payout.
- It is checked last, just before a payout. A run with the real models showed that an unclear photo raises the score, so an earlier check would have skipped the question about the photo.

## Limits known in advance

- The edits are made by our own script, not by real fraudsters.
- **Risk data will be synthetic.** No public data links claims to confirmed fraud. The model can only recover patterns we put in, so its scores will show that the method works, not that it catches real fraud.
- CORD bills are Indonesian receipts, not Indian ones.
- A small set of the owner's photos gives wide intervals.

## What does not work yet

- **No photo of real damage has been tested**, so nobody knows how often ADRIAN recognises real damage. No automatic refund has been made on a real damage photo either. This gap has been open since Phase 0.
- Copy detection flags 6% of innocent catalogue photos, above the 1% we set, and misses 89 of 100 copies with a banner over a corner.
- About one in three photos of a different item of the same type is accepted as the right item.
- Bill reading has not been tried on real Indian bills. It finds the right total on 73% of real Indonesian ones.
- The risk model has seen only invented claims.
- Copy detection compares each photo with every earlier one in memory. That is fine for a demo and must change before large numbers of claims (Phase 7).
- Photo size, sharpness and copy limits were set by judgement, not chosen on validation data.

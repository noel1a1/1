# Phase 3: Photos, bills and risk

Status: **started 31 December 2026.**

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

## Needs the owner's approval

| What | Size | Licence | Why |
|---|---|---|---|
| OpenCV (`opencv-python-headless`) | 47 MB | Apache 2.0 | Lines up small details to find edited copies; RapidOCR needs it too |
| RapidOCR | 27 MB | Apache 2.0 | Reads bills on the CPU |
| XGBoost | 55 MB | Apache 2.0 | Claim risk |
| SHAP | under 1 MB | MIT | Explains each risk score |
| Amazon Berkeley Objects image index | 6.4 MB | CC BY 4.0 | See below |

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

### Reused photos: two simple methods, both rejected

Real catalogue photos, validation only: 1,000 earlier photos, 1,000 innocent ones, 200 photos edited in nine ways.

| Method | Edited copies caught | Innocent photos flagged (95%) |
|---|---|---|
| Perceptual hash | 31% of 1,800 | 0.8% (0.3 to 1.6) |
| CLIP similarity | 17% of 1,800 | 0.8% (0.3 to 1.6) |

- The hash catches mirrored (100%), shrunk (88%) and re-saved (76%) copies, but no cropped, turned or covered ones.
- CLIP finds 95% of copies only when it also flags 32% of innocent photos, because catalogue photos look alike. It may still be useful for shortlisting.
- The app is unchanged and still catches only identical pixels. The test photos have not been used.

## Limits known in advance

- The edits are made by our own script, not by real fraudsters.
- **Risk data will be synthetic.** No public data links claims to confirmed fraud. The model can only recover patterns we put in, so its scores will show that the method works, not that it catches real fraud.
- CORD bills are Indonesian receipts, not Indian ones.
- A small set of the owner's photos gives wide intervals.

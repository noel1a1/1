# Phase 1: Data

Status: **English only, by the owner's decision of 31 December 2026. The approved English and image sets are in `data/sources.yaml`. Svarah waits for its access terms, and Kaputt is undecided.**

"English" here means Indian English and other English, reported separately. Hindi and Hinglish are paused, not deleted.

## Main finding

No public dataset we found contains real customer claims labelled damaged, wrong, defective, missing or overcharged, in English. The 300-claim test set has to be collected by us.

## Public datasets (kept in `D:/adrian-cache`)

| Dataset | Use | Licence | Download | Limits |
|---|---|---|---|---|
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | Training examples of messages that are not claims (order tracking, passwords) | CDLA-Sharing 1.0 | 19 MB | Synthetic, English only. None of our five claim types is labelled |
| [DynaSent](https://github.com/cgpotts/dynasent) | Sentiment | CC BY 4.0 | 17 MB | Yelp reviews and written examples, not complaints. |
| [FLEURS English](https://huggingface.co/datasets/google/fleurs) (US), test | Regular English speech error | CC BY 4.0 | 290 MB | Read sentences, clean audio. |
| [Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) | Indian English speech error | CC BY 4.0 | 1.1 GB | Owner must accept sharing contact details on Hugging Face |
| [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), small images and listings | Item match | CC BY 4.0 | 3.1 GB | Catalogue photos, not phone photos |
| [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), test split | Bill reading | CC BY 4.0 | 234 MB | Not Indian bills, so we also need our own |

## Needs a separate decision: Kaputt

[Kaputt](https://huggingface.co/datasets/amazon/kaputt) is the best match for damage: over 230,000 Amazon logistics images, more than 29,000 with defects.

- Terms: CC BY-NC-ND 4.0 plus extra terms, for education and computer vision research only. The full licence was read in Phase 3 and Kaputt is not recommended: see `PHASE_3.md`.
- The owner must read and accept the terms personally, giving name and institution.
- Until the terms are read, assume that neither the images nor a model trained on them can be published or used in the hosted demo.
- Start with the 526 MB sample. The full set is about 328 GB; cropped query images alone are 32 GB.
- Fallback: [VisA](https://github.com/amazon-science/spot-diff) (CC BY 4.0, 1.9 GB) shows circuit boards, candles and snacks, which is a weak fit.

## Rejected

| Dataset | Reason |
|---|---|
| Damaged_Parcel_boxes (Hugging Face, "MIT") | Lists only file paths, and the names look like stock-photo sites, so the uploader probably could not grant that licence |
| hblim/customer-complaints | Written by ChatGPT; different categories |
| Amazon Reviews 2023, including customers' photos | No licence: its makers say they cannot give one. The photos belong to the reviewers, and are only links to Amazon, whose terms forbid automated collection. Checked again on 2 January 2027 for damage photos |
| IndicVoices | 3.3 TB in storage, far more than we need |
| Roboflow damaged-box sets | Origin of the images not established |

## Our own data

**Changed on 31 December 2026: the owner has no volunteers, so test claims are generated.** This departs from the original plan, which kept synthetic text out of the test set. To keep results honest they have their own splits and are always reported as synthetic. Details: `docs/DATA_REPORT.md`.

- The volunteer materials in `docs/collection/` stay, in case people can be found later.
- Damage photos and voice claims cannot be replaced by generated text. Speech will be measured on Svarah and FLEURS, and damage photos are still undecided.

## Work order

1. Record format, source register and split rules, with tests.
2. Consent note, scenario cards and labelling guide.
3. Approved downloads, with checksums recorded.
4. Near-duplicate removal across splits.
5. Generate the claims; the owner labels 100 without seeing the labels.
6. Data report: sources, licences, class balance and bias.

## Risks

- **No result on claims from real customers.** This is the project's biggest weakness, and every report must say so.
- One AI author means less variety than real messages, so scores may be too high or too low.
- Customers may still write in Hinglish. The Phase 0 baseline knows some, but it is not measured or claimed.
- Results on read speech may not carry over to spoken complaints.

# Phase 1: Data

Status: **English only, by the owner's decision of 31 December 2026. The approved English and image sets are in `data/sources.yaml`. FLEURS English and DynaSent wait for approval, Svarah for its access terms, and Kaputt is undecided.**

"English" here means Indian English and other English, reported separately. Hindi and Hinglish are paused, not deleted.

## Main finding

No public dataset we found contains real customer claims labelled damaged, wrong, defective, missing or overcharged, in English. The 300-claim test set has to be collected by us.

## Public datasets (kept in `D:/adrian-cache`)

| Dataset | Use | Licence | Download | Limits |
|---|---|---|---|---|
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | Training examples of messages that are not claims (order tracking, passwords) | CDLA-Sharing 1.0 | 19 MB | Synthetic, English only. None of our five claim types is labelled |
| [DynaSent](https://github.com/cgpotts/dynasent) | Sentiment | CC BY 4.0 | 17 MB | Yelp reviews and written examples, not complaints. **Not yet approved** |
| [FLEURS English](https://huggingface.co/datasets/google/fleurs) (US), test | Regular English speech error | CC BY 4.0 | 290 MB | Read sentences, clean audio. **Not yet approved** |
| [Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) | Indian English speech error | CC BY 4.0 | 1.1 GB | Owner must accept sharing contact details on Hugging Face |
| [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), small images and listings | Item match | CC BY 4.0 | 3.1 GB | Catalogue photos, not phone photos |
| [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), test split | Bill reading | CC BY 4.0 | 234 MB | Not Indian bills, so we also need our own |

## Needs a separate decision: Kaputt

[Kaputt](https://huggingface.co/datasets/amazon/kaputt) is the best match for damage: over 230,000 Amazon logistics images, more than 29,000 with defects.

- Terms: CC BY-NC-ND 4.0 plus extra terms, for education and computer vision research only. We have not read the full licence file, which is behind the access form.
- The owner must read and accept the terms personally, giving name and institution.
- Until the terms are read, assume that neither the images nor a model trained on them can be published or used in the hosted demo.
- Start with the 526 MB sample. The full set is about 328 GB; cropped query images alone are 32 GB.
- Fallback: [VisA](https://github.com/amazon-science/spot-diff) (CC BY 4.0, 1.9 GB) shows circuit boards, candles and snacks, which is a weak fit.

## Rejected

| Dataset | Reason |
|---|---|
| Damaged_Parcel_boxes (Hugging Face, "MIT") | Lists only file paths, and the names look like stock-photo sites, so the uploader probably could not grant that licence |
| hblim/customer-complaints | Written by ChatGPT; different categories |
| Amazon Reviews 2023 | No licence stated on its Hugging Face page; 1.5 TB in storage |
| IndicVoices | 3.3 TB in storage, far more than we need |
| Roboflow damaged-box sets | Origin of the images not established |

## Our own data

| Set | Target | How |
|---|---|---|
| Claims | About 400 in English: 300 test, 100 for thresholds | About 20 volunteers write about 20 each from scenario cards, in their own words |
| Damage photos | About 100 damaged, 100 intact | Owner and volunteers photograph items they already have |
| Voice claims | About 60 clips | Volunteers read or speak some of their claims |
| Bills | About 30 | Invented DemoKart bills, printed and photographed. Marked synthetic |

- These are **role-played claims by real people**, not real customer claims. Every report will say so.
- The cards show a situation, never the label or suggested wording.
- Volunteers sign a short consent note and may withdraw. No names, phone numbers, addresses or real order numbers are collected.
- The owner labels all claims. A second person labels at least 100 without seeing those labels. We report Cohen's kappa.
- Synthetic training text is stored apart and marked. It never enters the test set.

## Work order

1. Record format, source register and split rules, with tests.
2. Consent note, scenario cards and labelling guide.
3. Approved downloads, with checksums recorded.
4. Near-duplicate removal across splits. All claims by one volunteer stay in one split.
5. Collection and labelling.
6. Data report: sources, licences, class balance and bias.

## Risks

- **Collection is the slowest part and depends on people.** With 200 claims instead of 300, results still work but intervals are wider.
- One owner recruiting friends gives a narrow group by age, city and language. The report must say so.
- Volunteers in India will mostly write Indian English. Results for other English will rest on few claims unless some writers come from elsewhere.
- Customers may still write in Hinglish. The Phase 0 baseline knows some, but it is no longer measured or claimed.
- Results on read speech may not carry over to complaints, hence the 60 voice clips.

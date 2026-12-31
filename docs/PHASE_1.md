# Phase 1: Data

Status: **the seven open datasets were approved on 31 December 2026 and are registered in `data/sources.yaml`. Svarah waits for its access terms. Kaputt is undecided.** Licences and sizes were read from the source pages that day.

## Main finding

No public dataset we found contains real customer claims labelled damaged, wrong, defective, missing or overcharged, in English or Hinglish. The 300-claim test set has to be collected by us.

## Proposed downloads (about 5.3 GB, to `D:/adrian-cache`)

| Dataset | Use | Licence | Download | Limits |
|---|---|---|---|---|
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | Training examples of messages that are not claims (order tracking, passwords) | CDLA-Sharing 1.0 | 19 MB | Synthetic, English only. None of our five claim types is labelled |
| [SentiMix Hinglish](https://zenodo.org/records/3974927) | Sentiment in Hinglish | CC BY 4.0 (Zenodo) | 3 MB | Tweets, not complaints |
| [FLEURS Hindi](https://huggingface.co/datasets/google/fleurs), dev and test | Hindi speech error | CC BY 4.0 | 381 MB | Read sentences, clean audio |
| [Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) | Indian English speech error | CC BY 4.0 | 1.1 GB | Owner must accept sharing contact details on Hugging Face |
| [MUCS 2021 Hindi-English](https://www.openslr.org/104/), test | Hinglish speech error | CC BY-SA 4.0 | 444 MB | Technical lectures, not complaints |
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
| MUCS mirror on Hugging Face | Labelled CC BY, but the original is CC BY-SA. Use the original |
| Roboflow damaged-box sets | Origin of the images not established |

## Our own data

| Set | Target | How |
|---|---|---|
| Claims | About 400, half Hinglish: 300 test, 100 for thresholds | About 20 volunteers write about 20 each from scenario cards, in their own words |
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
- Results on lecture or read speech may not carry over to complaints, hence the 60 voice clips.

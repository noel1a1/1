# Data report

Status: **ADRIAN's test claims are synthetic.** The owner has no volunteers, so an AI assistant wrote them. No result on them shows how ADRIAN treats real customers.

Sources, licences, exact versions and checksums: `data/sources.yaml`. Numbers come from `evaluation/data_report.py`.

## Public datasets

| Dataset | Contents | Licence | Real or synthetic |
|---|---|---|---|
| SentiMix Hinglish (paused) | 14,000 training, 3,000 validation, 3,000 test tweets | CC BY 4.0 | Real |
| DynaSent | 93,553 training, 4,320 validation, 4,320 test sentences | CC BY 4.0 | Real reviews, and sentences written by crowd workers |
| FLEURS English (US), test | 647 clips, 350 sentences, 106 min | CC BY 4.0 | Real |
| Bitext | 26,872 messages, 24,072 distinct, 27 intents | CDLA-Sharing 1.0 | **Synthetic**, training only |
| FLEURS Hindi (paused) | dev 239 clips (43 min), test 418 clips (81 min) | CC BY 4.0 | Real |
| Amazon Berkeley Objects | 147,702 listings, 147,127 with a main photo; 398,212 images | CC BY 4.0 | Real |
| CORD v2 test | 100 bills, 95 with a marked total | CC BY 4.0 | Real |
| Svarah | *Waiting for the owner to accept its access terms* | CC BY 4.0 | Real |

## Problems found

- **SentiMix leaks** (paused; kept here for later). 238 of 3,000 validation tweets and 237 of 3,000 test tweets (8% each) have a near-copy in training. If it is used again, leave out the 564 training tweets involved and keep the held-out sets whole.
- **SentiMix has real usernames.** They and the links are masked as the file is read. Names of public figures inside sentences remain.
- **Bitext has none of our five claim types.** It only helps ADRIAN recognise messages that are not claims.
- The near-copy limit (0.85 similarity) is provisional and will be checked on the collected claims.

- **DynaSent:** 35 validation and 35 test sentences also appear in training. Leave those out of training.

## Balance and bias

- DynaSent training is 51% neutral, 29% positive and 20% negative; its test set is evenly split. Its topics are mostly businesses reviewed on Yelp.
- FLEURS English test clips are 64% female and 36% male.
- SentiMix test: neutral 37%, positive 33%, negative 30%. Much of it is political, and some is abusive.
- FLEURS clips are half female, half male, but they are read sentences. The 418 test clips cover only 265 different sentences.
- Product listings: 52% from India, 17% from the US. 44% are phone cases, so item-match results must be reported by product type.
- CORD bills are not Indian, so results may not carry over to GST invoices.

## Our own claims: synthetic

396 claims in `data/synthetic/claims_eval.txt`, written by Claude.

| | Validation | Test |
|---|---|---|
| Per claim type | 16 | 50 |
| Indian English / other English | 48 / 48 | 150 / 150 |
| Total | 96 | 300 |

- They are kept in `synthetic_validation` and `synthetic_test`. The splits named `validation` and `test` accept only claims written by people, and are empty.
- They are never used for training, and none is a near-copy of a training sentence (tested).
- **Limits:** one author wrote them all, so they are more alike than real messages. The Indian English is an AI's idea of it. The types are evenly balanced, which real claims are not. The labels came with the text and no person has checked them yet (`evaluation/label_check.py`).

## Baseline on these claims

The Phase 0 classifier scored macro F1 0.94 in cross-validation on its own style of sentence. On the synthetic test claims, which it had never seen:

| Group | Claims | Macro F1 | 95% interval |
|---|---|---|---|
| All | 300 | **0.57** | 0.51 to 0.62 |
| Indian English | 150 | 0.61 | 0.53 to 0.68 |
| Other English | 150 | 0.53 | 0.44 to 0.60 |

- At the 0.60 threshold it answers 40% of claims. It confidently called 32 claims damaged and 27 were (precision 0.84, 95% interval 0.71 to 0.96).
- The five wrong ones would still need a matching photo showing damage before any payout.
- Raising the threshold does not fix it: on validation, precision on "damaged" stayed between 0.44 and 0.56 from 0.40 to 0.70. The model has to improve, which is Phase 2.
- **The test claims are now fixed.** Do not tune on them.

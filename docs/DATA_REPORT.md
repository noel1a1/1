# Data report

Status: **public data only. The ADRIAN test set does not exist yet**, because no claims have been collected.

Sources, licences, exact versions and checksums: `data/sources.yaml`. Numbers come from `evaluation/data_report.py`.

## Public datasets

| Dataset | Contents | Licence | Real or synthetic |
|---|---|---|---|
| SentiMix Hinglish | 14,000 training, 3,000 validation, 3,000 test tweets | CC BY 4.0 | Real |
| Bitext | 26,872 messages, 24,072 distinct, 27 intents | CDLA-Sharing 1.0 | **Synthetic**, training only |
| FLEURS Hindi | dev 239 clips (43 min), test 418 clips (81 min) | CC BY 4.0 | Real |
| MUCS 2021 Hinglish test | *Pending: still downloading* | CC BY-SA 4.0 | Real |
| Amazon Berkeley Objects | 147,702 listings, 147,127 with a main photo. *Images pending* | CC BY 4.0 | Real |
| CORD v2 test | 100 bills, 95 with a marked total | CC BY 4.0 | Real |
| Svarah | *Waiting for the owner to accept its access terms* | CC BY 4.0 | Real |

## Problems found

- **SentiMix leaks.** 238 of 3,000 validation tweets and 237 of 3,000 test tweets (8% each) have a near-copy in training. We will leave out the 564 training tweets involved and keep the held-out sets whole.
- **SentiMix has real usernames.** They and the links are masked as the file is read. Names of public figures inside sentences remain.
- **Bitext has none of our five claim types.** It only helps ADRIAN recognise messages that are not claims.
- The near-copy limit (0.85 similarity) is provisional and will be checked on the collected claims.

## Balance and bias

- SentiMix test: neutral 37%, positive 33%, negative 30%. Much of it is political, and some is abusive.
- FLEURS clips are half female, half male, but they are read sentences. The 418 test clips cover only 265 different sentences.
- Product listings: 52% from India, 17% from the US. 44% are phone cases, so item-match results must be reported by product type.
- CORD bills are not Indian, so results may not carry over to GST invoices.

## Our own claims

None yet. Materials: `docs/collection/`. Plan about 400 claims: 300 for the test set and 100 for choosing thresholds.

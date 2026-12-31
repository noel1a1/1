# Phase 0 results

Measured on 31 December 2026: Ryzen 5 5600H, 16 GB RAM, RTX 3050 Ti 4 GB. Every set here is tiny. These results show the path works, not how accurate ADRIAN is.

| What | Data | Result |
|---|---|---|
| Rule and flow tests | Fake models | 115 of 115 pass |
| Safety checks removed one at a time | 13 deliberate breaks | 12 caught at first. The missed one now has direct tests |
| Claim classifier | 120 **synthetic** sentences, 5-fold cross-validation, 5 shuffles | Macro F1 0.94. Optimistic: the same author wrote training and validation text |
| Llama's next step, tuned on | 10 **synthetic** cases | 10 of 10 |
| Llama's next step, held out | 10 **synthetic** cases, run once | 9 of 10 (95% interval 60% to 98%), median 0.5 s |
| Payouts after the checker | The same 20 cases, none deserving one | 0 of 20 |
| Whisper small on CPU | 1 **real** recording, 64 s, Indian English | Readable, about 22 s. No word error rate yet |
| CLIP | 1 **real** photo of an undamaged earbuds case | Item match 0.997, damage 0.02 |

## Real claims through the full path

| Claim | Result |
|---|---|
| Real recording (earbuds not charging) and real photo | Read as defective, sent to a person, 23.7 s |
| Typed "arrived broken, refund" with the same undamaged photo | Llama consulted, asked for a clearer photo, 2.5 s |
| "the thing is bad, fix this" | Llama consulted, asked what went wrong, 0.5 s |
| Electric shock | Sent to a person |
| Damage reported after 20 days | Refused with the policy section, person offered |

## What does not work yet

- **No real photo of a damaged item has been tested.** Automatic refunds and replacements are proven only with fake models.
- All thresholds are provisional. The claim-type limit came from synthetic text; the photo and speech limits are judgement.
- Safety, legal and "talk to a person" screens are keyword lists. Unusual wording will get past them.
- Reused photos are caught only if the pixels are identical. Cropped or edited copies are not.
- Llama's job is narrow: ask or escalate. Phase 4 widens and measures it.
- No sentiment model yet, so there is no priority order. The brief names no phase for it; Phase 2 is proposed.
- Rule 9 (learning) cannot be tested before Phase 6.
- The screen has no login. Anyone using it can pick any demo customer. Reviewers can read cases but not decide them.
- Refused customers must type "talk to a person" for a review.

## Rules checked

- [Government reply to Parliament](https://fcainfoweb.nic.in/PMS/writereaddata/2021_LS_B_1317.pdf): acknowledge complaints in 48 hours, resolve in one month.
- [2026 amendment, reproduced by TaxGuru](https://taxguru.in/corporate-law/consumer-protection-commerce-amendment-rules-2026.html): from 1 January 2027, give the customer a copy of the recorded complaint. ADRIAN does this in every reply.

The gazette text itself has not been read. A lawyer should review these controls.

# Model cards

"Synthetic" means text written by an AI model. "Invented" means numbers made up by a program. Ranges are 95% intervals. No model may approve a payout by itself.

`uv run --group mlops python -m training.track` lists each trained model, its scores, its code version, and whether the file still matches the one that was measured. Training on another computer adds to that list.

## Claim type: fine-tuned DistilBERT

- **Use:** sorts a claim into damaged, wrong, defective, missing, overcharged or other.
- **Trained on:** 1,271 synthetic English claims, mostly written by Llama 3.2. Base model Apache 2.0.
- **Score:** macro F1 0.78 (0.74 to 0.83) on 300 synthetic claims, against 0.63 for a word-count baseline on the same training data. Indian English 0.79, other English 0.78.
- **Weak points:** often wrong while very sure. Llama without any training scores higher (0.86). No real customer claim has been tested.
- **So:** its answer counts only when Llama agrees. Then 200 of 207 were right, 97% (93 to 99), and the other 93 claims get a question or a person.
- **Sharing:** the name must start with "Llama", because Llama wrote its training claims.

## Claim type: Llama-small-claim-type

- **Use:** stands in when DistilBERT has not been trained on this computer. 9 KB, ships with the code.
- **Trained on:** the same claims, on top of the policy search's text embeddings.
- **Score:** macro F1 0.84 on the same 300 synthetic claims. With Llama agreeing, 199 of 204 right, 98% (94 to 99).
- **Note:** it scored higher than the fine-tuned model on the test (0.84 against 0.78) and about the same on validation (0.78 against 0.74). It was built last, so DistilBERT was not replaced on the strength of a test score.

## Second opinion and planner: Llama 3.2 3B

- **Use:** the second opinion on claim type, and the next step for messages that code cannot plan.
- **Trained by us:** no. It is used as published, under Meta's community licence.
- **Score:** claim type macro F1 0.86 (0.82 to 0.90) on 300 synthetic claims. Next step 52 of 61 right, 85% (74 to 93), and none of 18 people who needed a person were left waiting.
- **Weak points:** sends some customers to a person too early. It is a single point of failure for automatic refunds.

## Speech: Whisper, small, English

- **Score:** 7.3% of words wrong (5.9 to 8.8) on 150 real US English clips. 3.7% on synthetic Indian voices.
- **Weak points:** **real Indian English is unmeasured.** Slow on the CPU: about 10 seconds for a 15-second recording.

## Photo checks: CLIP, OpenCV

| Check | Score | Weak point |
|---|---|---|
| Damage, not trained by us | 0.3% of 3,011 real photos of undamaged goods passed both this and the item check | **How much real damage it misses is unknown** |
| Right item, trained layer | Accepts 92.2% (91.1 to 93.1) of right photos and 0.9% of other types, real catalogue photos | Accepts 34.5% of look-alikes of the same type |
| Reused photo | Finds 84% of edited copies (900 real photos) | Flags 6.0% of innocent photos. Finds 11 of 100 copies with a banner over a corner. Slow beyond about 10,000 photos |

## Bill reading: RapidOCR and our rules

- **Score:** right total on 73% (59 to 84) of 55 real Indonesian bills, unreadable on 25%, wrong on 2%.
- **Weak points:** no real Indian bill has been tested. A bill can hold a payout back but never cause one.

## Claim risk: XGBoost

- **Trained on:** 30,000 **invented** claims.
- **Score:** finds 66% (61 to 70) of invented abuse while sending 3.0% of honest claims to a person. Brier score 0.027. SHAP gives the reasons shown to reviewers.
- **Do not say** that it detects fraud. We wrote the patterns it learned.
- It never sees wording, mood or language, and a low score never helps a claim.

## Sentiment: fine-tuned DistilBERT

- **Use:** orders the queue for people. It cannot reach the decision.
- **Score:** macro F1 0.72 (0.70 to 0.73) on 4,285 real sentences labelled by people. Kappa 0.57.
- **Weak points:** trained on reviews, not claims. Misses about half of negative sentences.

## Policy search: sentence embeddings

- **Score:** the right section is in the first three for 84% (74 to 92) of 59 synthetic questions.
- **Weak point:** it cannot tell when no policy covers a question.

## Learned from reviewers

- **Use:** breaks ties when the two claim-type models disagree. Off until a manager switches a version on.
- **Score:** settled 13 more of 300 synthetic claims, all 13 right. The true rate could be as low as 75%.

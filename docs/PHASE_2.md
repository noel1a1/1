# Phase 2: Text and speech models

Status: **built 31 December 2026, waiting for the owner's approval.** Scope: Indian English and other English.

## Goal

Replace the Phase 0 claim classifier, which scores macro F1 0.57 on synthetic test claims, and measure speech recognition.

## Steps

| # | Step | How it is judged |
|---|---|---|
| 1 | Llama 3.2 3B writes training claims, then labels them again without seeing the intended label | Share of labels that agree |
| 2 | Retrain the TF-IDF baseline on them, so the comparison is fair | Synthetic validation |
| 3 | Fine-tune DistilBERT over three seeds | Mean and spread against the baseline |
| 4 | Choose the confidence threshold | Validation only, never the test |
| 5 | Speech: word error rate on FLEURS (US) and Svarah (Indian) | Real speech, 95% interval |
| 6 | Speech: how often errors change the claim type | Synthetic claims in Windows' Indian, UK and US voices |
| 7 | Sentiment model, used for queue priority only (rule 5) | DynaSent, against the baseline |

## Needs the owner

- Decided on 31 December 2026: a claim type counts as sure only when DistilBERT and Llama agree.
- **Svarah** access terms, for the only real Indian English speech.
- Transformers and DistilBERT were approved and added on 31 December 2026.

## Limits known in advance

- All claim text is synthetic. Training claims come from Llama and test claims from Claude, so the test does not repeat the training author's phrasing, but both are AI.
- Built-in voices are clear and noise-free. Real phone recordings will be harder.
- Llama's licence asks that a distributed model trained on its output has a name starting with "Llama", and that we show "Built with Llama". This must be checked before any model is published.
- Validation has 96 claims, so small differences between models there mean little.

## Results so far

### Speech

| Test | Data | Clips | Word error rate (95%) |
|---|---|---|---|
| FLEURS, US English, read sentences | **Real** | 150 | 7.3% (5.9 to 8.8) |
| Claims in Windows' Indian voices | Synthetic | 60 | 3.7% (2.2 to 5.5) |
| Claims in Windows' UK and US voices | Synthetic | 60 | 2.5% (0.9 to 4.6) |

- Spelling variants such as "splendor" count as errors.
- Speech errors changed the claim type in 7 of 120 synthetic claims with the new classifier: 5 of 60 in Indian voices (8%, 2 to 17) and 2 of 60 in UK and US voices (3%, 0 to 8). The Phase 0 classifier changed on 2.
- What matters more is the claims ADRIAN is sure about: typed 81, of which 76 right; spoken 84, of which 77 right.
- No real Indian English speech has been measured. Run alone, Whisper handles 1.5 seconds of audio per second (40 real clips), so a 15-second recording takes about 10 seconds. That is slow for a chat.

### Training claims

Llama wrote 1,413 claims. Its blind second label matched on 1,141 (81%). Samples show errors in both the first and the second labels.

**Correction:** 60 of the 1,413 were Hinglish although Llama was asked for English. A word-list filter now removes them (38 had matching labels). DistilBERT trains on 1,271 English claims: the matching Llama claims plus the Phase 0 English patterns. The first five rows of the next table were measured before the filter.

### Claim type, on 96 synthetic validation claims

| Model | Training claims | Macro F1 (95%) |
|---|---|---|
| Baseline, Phase 0 sentences | 495 | 0.53 (0.42 to 0.63) |
| Baseline, Llama claims | 1,413 | 0.59 (0.49 to 0.69) |
| Baseline, Llama claims with matching labels | 1,141 | 0.59 (0.49 to 0.68) |
| Baseline, Llama's second labels | 1,413 | 0.54 (0.43 to 0.62) |
| Baseline, Phase 0 + matching Llama claims | 1,636 | 0.63 (0.53 to 0.72) |
| Baseline, English only | 1,271 | 0.62 (0.52 to 0.71) |
| DistilBERT, English only, 3 seeds | 1,271 | mean 0.74, spread 0.01 |
| **Llama 3.2 3B itself, no training** | 0 | **0.81 (0.72 to 0.88)** |

- The rule fixed beforehand was the lowest threshold where 90% of answered claims are right. DistilBERT alone met it on only one of three seeds: it is often wrong while very sure.
- Where DistilBERT (seed 0) and Llama agreed, 60 of 64 were right. That rule, seed 0 and the existing 0.60 threshold were committed (`0d14707`) before the test was run.
- Claude wrote both Llama's label descriptions and these claims, which may flatter Llama.

### Claim type, on 300 synthetic test claims (run once)

Macro F1 with 95% intervals.

| Model | All (300) | Indian English (150) | Other English (150) |
|---|---|---|---|
| Phase 0 baseline | 0.57 (0.51 to 0.62) | 0.61 (0.53 to 0.68) | 0.53 (0.44 to 0.60) |
| Baseline, same training claims as DistilBERT | 0.63 (0.58 to 0.68) | 0.69 (0.61 to 0.75) | 0.58 (0.50 to 0.65) |
| **DistilBERT, seed 0** | **0.78 (0.74 to 0.83)** | 0.79 (0.72 to 0.85) | 0.78 (0.71 to 0.84) |
| Llama 3.2 3B, no training | 0.86 (0.82 to 0.90) | 0.84 (0.78 to 0.90) | 0.89 (0.83 to 0.93) |

- Three seeds: mean 0.78, spread 0.01.
- Fine-tuning gains 0.15 over the baseline on the same data (0.10 to 0.21).
- DistilBERT is 0.08 **worse** than Llama (0.02 to 0.14).
- DistilBERT takes 35 ms a claim on the CPU; Llama 0.4 s on the GPU (median of 96, run alone; the earlier 1.4 s was measured with other work running).

What happens when ADRIAN would act on the claim type (threshold 0.60, exact 95% intervals):

| Rule | Claims it is sure about | Right | Called damaged | Right |
|---|---|---|---|---|
| Phase 0 baseline | 121 of 300 | 79% (71 to 86) | 32 | 27 |
| DistilBERT alone | 276 of 300 | 82% (76 to 86) | 43 | 41 |
| **DistilBERT and Llama agree** | **207 of 300** | **97% (93 to 99)** | **33** | **33** |

- 33 of 33 does not mean never wrong: the interval is 89% to 100%.
- Agreement asks or escalates on 31% of claims, and calls Llama for every claim.
- The app now uses this rule. Its Llama gave the same answer as measured on all 96 validation claims. A disagreement leads to a question or a person; a failed Llama leads to a person.

### Sentiment, on real sentences

DynaSent: real English sentences, mostly from reviews, labelled by people. 4,285 test sentences, scored once.

| Model | Macro F1 (95%) | Agreement with people (kappa) |
|---|---|---|
| Baseline, same 24,000 training sentences | 0.65 (0.63 to 0.66) | 0.47 |
| **DistilBERT, one seed** | **0.72 (0.70 to 0.73)** | 0.57 |

- A customer counts as upset at 0.65 or more, the lowest step where 80% of flagged dev sentences were truly negative. On the test, 817 were flagged and 83% (80 to 85) were truly negative. It finds 47% of negative sentences, so it misses about half.
- On 96 synthetic validation claims it marks 20% as upset.
- The seed and cut-off were set before the test run, but a style error stopped the commit that should have recorded that first. Nothing was changed after the test.
- **Weak point:** it was trained on reviews. No claims have been labelled for mood, so accuracy on claims is unknown.
- Only one seed was trained (45 minutes), so there is no spread to report.

**How it is used.** People see waiting claims in this order: safety, legal, waiting over 24 hours, upset customers, then oldest first. It runs after the decision and reply, in its own table, and a failure only costs a claim its place among upset customers. Tests check that calm, furious and broken scores all give the same decision.

**Safety gap found and closed:** "Phone gets too hot to hold while charging" was not caught by the safety words. Overheating, sparks and melting now are. The words can still be avoided by unusual phrasing.

## What does not work yet

- **No real Indian English speech has been measured.** Svarah needs the owner to accept its terms.
- All claim-type scores are on AI-written claims whose labels no person has checked.
- Speech takes about 10 seconds for a 15-second recording.
- A new computer has to train both models once: about 25 and 45 minutes. This has not been tried on another machine.
- Photo and speech thresholds are still provisional.
- Llama is a single point of failure for automatic refunds: if it stops, every claim goes to a person.

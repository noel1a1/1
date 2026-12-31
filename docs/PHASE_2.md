# Phase 2: Text and speech models

Status: **started 31 December 2026.** Scope: Indian English and other English.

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
| 7 | Sentiment model, used for queue priority only (rule 5) | DynaSent, plus the baseline |

## Needs the owner's approval

- **Transformers library** and the **DistilBERT** weights (268 MB, Apache 2.0). A new major dependency. Training runs on the CPU, so the large CUDA download is not needed unless it proves too slow.
- **Svarah** access terms, for the only real Indian English speech.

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
- Speech errors changed the claim type in 2 of 120 synthetic claims, measured with the Phase 0 classifier.
- No real Indian English speech has been measured. Speed was 1.2 seconds of audio per second while Llama ran alongside; it needs timing alone.

### Training claims

Llama wrote 1,413 usable claims. Its blind second label matched on 1,141 (81%). Samples show errors in both the first and the second labels.

### Claim type, on 96 synthetic validation claims

| Model | Training claims | Macro F1 (95%) |
|---|---|---|
| Baseline, Phase 0 sentences | 495 | 0.53 (0.42 to 0.63) |
| Baseline, Llama claims | 1,413 | 0.59 (0.49 to 0.69) |
| Baseline, Llama claims with matching labels | 1,141 | 0.59 (0.49 to 0.68) |
| Baseline, Llama's second labels | 1,413 | 0.54 (0.43 to 0.62) |
| Baseline, Phase 0 + matching Llama claims | 1,636 | 0.63 (0.53 to 0.72) |
| **Llama 3.2 3B itself, no training** | 0 | **0.81 (0.72 to 0.88)** |

- Llama takes about 1.4 s a claim (timed with the tests running alongside), against milliseconds for the baseline, and gives no confidence score. ADRIAN needs one to know when to ask.
- Claude wrote both Llama's label descriptions and the validation claims, which may flatter Llama.
- **DistilBERT now has to beat 0.81, not just the baseline,** or be close to it and much faster.
- Nothing here has been run on the synthetic test claims, and the app still uses the Phase 0 classifier.

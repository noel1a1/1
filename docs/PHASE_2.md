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

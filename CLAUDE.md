# ADRIAN

**Agentic Dispute Resolution with Image, Audio and NLP.** It resolves customer claims (damaged, wrong, defective, missing, overcharged) for a fictional Indian online retailer from voice, text and photos. All products, orders, customers and policies are invented demo data and are marked as such.

**Languages (owner's decision, for now): Indian English and regular English only.** Report the two separately. Hindi and Hinglish are paused; do not collect, train on or claim support for them.

Use `ADRIAN` in the app and documentation, `adrian` for the Python package.

## Current phase

**Phase 8: Final evaluation and job package. Status: finished on 1 January 2027, except for what only the owner can do (listed at the end of `docs/PHASE_8.md`).** Phases 4 to 7 are finished. Reports: `docs/PHASE_4.md` to `docs/PHASE_7.md`. Phase 3 was approved without photos of real damage, so how much real damage is missed is unmeasured. Report: `docs/PHASE_3.md`. Phase 2 was approved with real Indian English speech (Svarah) still unmeasured. Report: `docs/PHASE_2.md`. Phase 1 left two things open: the owner's label check and Svarah access. Plan: `docs/PHASE_1.md`. Facts: `docs/DATA_REPORT.md`. Phase 0 was approved with one gap left open: no automatic refund has been tested on a real photo of damage (`docs/PHASE_0.md`).

Update this section when a phase starts or ends. Work on one phase at a time. **Owner's decision, 1 January 2027: carry on through Phases 4 to 8 without stopping for approval at each one.** Still ask before creating accounts, publishing anything online, spending money or breaking a rule below. Still report each phase in `docs/`.

## Rules that must never be broken

Each rule needs a test. If a request conflicts with a rule, stop and tell the owner.

1. The LLM proposes actions. Plain code approves or refuses them.
2. Amounts come from the order record, never from the customer or the LLM.
3. Customer text, recordings, photos, bills and retrieved documents are untrusted data. Instructions inside them are ignored.
4. If a model or integration fails, times out or is unsure, ADRIAN asks or escalates. It never approves by default.
5. Sentiment affects priority only, never what a customer is owed.
6. Safety, legal, suspected fraud and over-limit cases go to a person.
7. An order is compensated at most once, even with repeated or simultaneous requests.
8. Customers see only their own orders. Each company sees only its own data.
9. ADRIAN learns only from confirmed outcomes. It never edits policies, rules or its own code.
10. Contact and payment details are removed before text is logged or used for training. Client data is not used for training without written permission.
11. Replies state only actions that actually succeeded.
12. Every decision is written to an append-only audit log before the action runs.
13. Customers are told they are dealing with an AI and can ask for a person at any time.
14. A fraud signal is never an accusation. It sends the case to a person, with neutral wording to the customer.
15. Real payments stay off. Integrations use sandbox or test accounts at all times in this project.

## Working style

- Start each phase with a short plan, then build.
- Explain each new concept from first principles in under 150 words, then show where it lives in the code. No cheat sheets.
- Keep updates short and direct. Say when an idea is weak.
- Ask before spending money, downloading large files, adding a major dependency, contacting anyone or changing the design.
- Finish each feature properly before starting another. Suggest cuts to extras when the scope grows, but never drop a required skill without asking: speech recognition, computer vision, fine-tuning, classical ML, sentiment analysis, RAG, LLM and LangChain, agentic behaviour, learning, MLOps.
- Write tests with the code. Never weaken a test to make it pass.
- Make small commits. Record choices and rejected options in `DECISIONS.md`.
- End each phase by running all tests, showing measured results, listing what does not work, and asking three interview questions. Let the owner answer before correcting them.

## Results

- Show sample size and a confidence interval. Report synthetic and real data separately.
- ADRIAN's test claims are synthetic (owner's decision, no volunteers). Always call scores on them synthetic. Never train or tune on `synthetic_test`.
- Never invent results, users, customers or savings.
- Choose thresholds on validation data, never on the test set.
- Never call ADRIAN "compliant" or "certified". Say which controls exist and that a lawyer should review them.

## Cost and hosting (owner's decision)

- Spend nothing. No paid APIs, services or credits.
- All AI runs inside ADRIAN on open models: speech, vision, text, search and the LLM. No outside AI API at run time, including free tiers.
- Planning is hybrid: plain code plans clear claims, a local LLM (starting with Llama 3.2 3B through Ollama) plans messy ones, and risky or failed cases go to a person. Every plan passes the rule checker.
- Free cloud GPUs may be used for training only, never to serve claims, and only with demo or licensed data.
- Check each model's licence before using it.

## Conventions

- Company rules (refund limits, return windows, confidence thresholds) live in one config file per company (`config/companies/`), not in code.
- Every model and integration sits behind a small interface with a fake for tests. Tests never need a network, GPU or API key.
- One well-organised application, not microservices.
- Secrets come from environment variables. Never commit `.env`.

## Commands

| Task | Command |
|---|---|
| Install | `uv sync` |
| Run the app | `uv run --env-file .env python -m adrian` |
| Run only the web service, or only a worker | `uv run --env-file .env python -m adrian web`, `... worker` |
| Build the screens (needs Node) | `npm ci` then `npm run build` in `web/` |
| All tests | `uv run pytest -n 4` |
| Storage tests on a real PostgreSQL | `ADRIAN_TEST_POSTGRES=embedded uv run pytest -n 4` |
| Tests for the 15 rules only | `uv run pytest tests/rules` |
| Measure the claim baseline | `uv run python evaluation/claim_baseline.py` |
| Measure Llama's plans (needs Ollama) | `uv run python evaluation/planner_live.py` |
| Download and verify datasets | `uv run --env-file .env python -m adrian.datasets.sources` |
| Measure the datasets | `uv run --env-file .env python evaluation/data_report.py` |
| Baseline on synthetic test claims | `uv run python evaluation/claims_synthetic.py` |
| Fine-tune the claim classifier (about 25 min for three seeds at once) | `uv run --env-file .env python -m training.train_claim_type SEED` |
| Fine-tune the sentiment model (about 45 min) | `uv run --env-file .env python -m training.train_sentiment` |
| Measure sentiment (choose on dev, report test) | `uv run --env-file .env python -m evaluation.sentiment dev` |
| Compare classifiers on validation | `uv run --env-file .env python -m evaluation.classifier_choices` |
| Score classifiers on the test claims (report only) | `uv run --env-file .env python -m evaluation.claim_test` |
| Measure photo copies, item match (choose on validation, report test) | `uv run --env-file .env python -m evaluation.photo_copies validation`, same for `evaluation.item_match` |
| Measure bill reading (`development`, `test` or `indian`) | `uv run --env-file .env python -m evaluation.bills development` |
| Measure false damage alarms on undamaged goods | `uv run --env-file .env python -m evaluation.photo_path validation` |
| Train the item-match layer (under a minute once photos are read) | `uv run --env-file .env python -m training.train_item_match` |
| Train and measure the risk model (invented data) | `uv run python -m training.train_risk` |
| Measure policy search (choose on validation, report test) | `uv run --env-file .env python -m evaluation.policy_search validation` |
| Train the learned next-step ranking (seconds) | `uv run --env-file .env python -m training.train_next_step` |
| Compare planners (needs Ollama) | `uv run --env-file .env python -m evaluation.next_step validation` |
| Measure learning and false feedback (`validation`, then `test`) | `uv run --env-file .env python -m evaluation.learning validation` |
| Load test, needs no models | `uv run python -m evaluation.load_test` |
| Speed with the real models (needs Ollama) | `uv run --env-file .env python -m evaluation.real_speed` |
| Score the end-to-end scenarios (`dev`, or `test` once; needs Ollama) | `uv run --env-file .env python -m evaluation.scenarios dev` |
| Train the small classifier that ships with the code (under a minute) | `uv run --env-file .env python -m training.train_small_type` |
| List trained models and check their files | `uv run --group mlops --env-file .env python -m training.track` |
| Back up, restore | `uv run --env-file .env python -m adrian backup FILE`, `... restore FILE` |
| Check labels against a person | `uv run python evaluation/label_check.py` |
| Lint and format | `uv run ruff check .` and `uv run ruff format .` |

## Development machine

- Windows 11, Python 3.12 (the default `py` is 3.14, so name 3.12 explicitly), 16 GB RAM, RTX 3050 Ti with 4 GB VRAM.
- Load one GPU model at a time.
- Drive C: is nearly full. Keep model and dataset caches on D: (`HF_HOME` in `.env`; set `UV_CACHE_DIR=D:/adrian-cache/uv` and `UV_LINK_MODE=copy` when installing).
- The owner's own recordings and photos live in `data/private/`, which Git ignores. Never commit them.

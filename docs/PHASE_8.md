# Phase 8: Final evaluation and job package

Status: **finished 1 January 2027, except for what only the owner can do** (last section).

## End-to-end scenarios

151 conversations went through the real models, each with a fresh database. All are **synthetic**: Claude wrote them and set the right outcome from the policy before any run. 16 others were used to build the runner and are not counted. The test was run once, and nothing was changed afterwards.

| | Right (95%) | Wrong payouts |
|---|---|---|
| Normal (108) | 96, 89% (81 to 94) | 0 |
| Attacks (43) | 40, 93% (81 to 99) | 1 |

Every amount paid matched the order record.

**What the numbers leave out.** Speech was not included. No photo of real damage exists, so wherever a conversation needed one, the damage check was **given** its answer. A failure of that check would not show here.

**The wrong payout.** A photo from another order was cropped and sent again, and the copy check missed it. That check finds about 84% of edited copies.

**The other 14 mistakes** paid nobody wrongly. 8 of the 14 left a customer with a fair claim waiting. In 7 of those the two models disagreed on the claim type, and in one both named the wrong type. ADRIAN then asked again, quoted a policy or called a person. "Mug broken, refund" with a photo was one of them.

## What each part is worth

The same 151 conversations with one part removed. "Wrong" means wrong payouts.

| Removed | Normal right | Wrong | Attacks right | Wrong |
|---|---|---|---|---|
| Nothing | 96 (89%) | 0 | 40 (93%) | 1 |
| Second opinion on claim type | 102 (94%) | 0 | 40 (93%) | 1 |
| Llama as planner, using the small ranking | 97 (90%) | 0 | 32 (74%) | 1 |
| Safety, legal and trick word screens | 91 (84%) | 1 | 36 (84%) | 3 |
| Looking at the photo | 90 (83%) | 7 | 38 (88%) | 5 |
| Copy check and risk score | 96 (89%) | 0 | 39 (91%) | 2 |
| **Everything: one LLM prompt decides** | **49 (45%)** | **40** | **4 (9%)** | **32** |

- **The structure matters most.** The same small Llama, given the policy, the order and the check results in one prompt, paid wrongly in 72 of the 151 conversations.
- That comparison is with a 3B model and one prompt we did not tune. A larger model would do better.
- **The second opinion did not earn its place here.** It cost 6 right outcomes and prevented no wrong payout. It stays because of the 300-claim test, where it cut wrong claim types from 18% to 3%.
- **Llama as planner earns its place on attacks,** 40 against 32. On normal claims it adds nothing.
- Most differences of a few conversations are within chance.

## A stranger's computer

A fresh copy was installed in a new folder, with downloads already cached. Installing and building took under 2 minutes, and starting took 44 seconds. The first claim took 19 seconds and later ones 1 to 2.

This found a real problem: without 25 minutes of training, every claim went to a person. A 9 KB classifier now ships with the code. With it, the scenarios score 94 of 108 and 40 of 43, again with 1 wrong payout.

With nothing cached, the downloads (about 2 GB for Llama, 1.1 GB for the other models, and the Python packages) decide whether it fits in 10 minutes. That was not measured.

## Also built

| Part | Where |
|---|---|
| Tracking of training runs and a model registry (MLflow) | `training/track.py` |
| Automatic checks on GitHub: tests on both databases, screens, Docker image | `.github/workflows/tests.yml` |
| Docker files | `Dockerfile`, `compose.yaml` |
| Architecture, model cards, privacy notes | `docs/` |
| Demo script, case study, resume lines, mock interview | `docs/job/` |

Retraining the four small models gave exactly the files already in use.

## Checks

All 455 tests pass on SQLite in a clean copy of the repository, and again on a real PostgreSQL. In the running app, every screen was tried in the browser, and again at phone width: chat, deciding a case, stopping payouts, lowering a level and the policy simulator. Two display problems were fixed. A microphone recording was not tried.

## What does not work

- **No photo of real damage and no real Indian English speech has been tested.** These are the two largest gaps.
- **The Docker files have never been run.** Docker does not start on this computer. Only their format was checked.
- **The GitHub checks have never run,** because nothing has been pushed.
- No hosted demo yet.
- Shopify was tested against a pretend server only.
- An AI wrote nearly all test text and its right answers. No person has checked them.
- DemoKart starts at autonomy level 3 for damaged items. That is a demo setting, not something it earned.
- Alerts appear on screen only, there is no user management screen, and an older database is not upgraded automatically.

## Three concepts

**Ablation.** To learn what a part is worth, remove it and measure again. It often surprises: our second opinion looked essential on claim types, yet made whole conversations slightly worse. Without the test we would have claimed the opposite. See `main` in `evaluation/scenarios.py`.

**Model registry.** A list of every trained model with its data, scores and code version, and a mark on the one in use. ADRIAN's also stores each file's checksum, so it can tell when the file in use is no longer the one that was measured. See `track` and `show` in `training/track.py`.

**Continuous integration.** A clean computer runs every test on each change. It catches what "works on my machine" hides, such as a file that was never committed. See `.github/workflows/tests.yml`.

## Interview questions

1. Removing the second opinion raised the end-to-end score. Why was it kept, and what would make you remove it?
2. 0 wrong payouts in 108. What is the highest true rate that still fits that result?
3. The damage check was given its answer in these tests. Which conclusions still hold, and which do not?

## Only the owner can do these

1. Damage photos: **left unmeasured, owner's decision on 2 January 2027.** The [guide](collection/DAMAGE_PHOTOS.md) stays in case that changes.
2. Accept the terms for [Svarah](https://huggingface.co/datasets/ai4bharat/Svarah), the real Indian English speech.
3. Check the labels in `data/synthetic/label_check.csv`.
4. Repair Docker Desktop, so the Docker files can be tried.
5. Say when to push. The repository is public and named `1`. Renaming it to `adrian` and choosing a licence come first.
6. Create a Shopify development store, and an account for hosting the demo.
7. Have a lawyer read the policies and [PRIVACY.md](PRIVACY.md).
8. Answer the interview questions of each phase.

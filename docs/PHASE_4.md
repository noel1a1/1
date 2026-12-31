# Phase 4: Knowledge and agent

Status: **finished 1 January 2027.** The owner asked for Phases 4 to 8 to run without an approval stop.

## What works now

- **Policies:** 33 dated sections, 12 of them exceptions to another section. A file with overlapping dates or unknown exceptions is refused.
- **Search by meaning.** Code always adds the section that governs the claim, so a poor search cannot hide it.
- **Exceptions are enforced, not only quoted.** Food must be reported within 2 days, and deliveries up to 30 September 2026 keep the older 10-day window. Food, furniture, the customer's own accident, and a torn box with a sound item all go to a person.
- **Every claim type** gets one question for the evidence a person will need, then goes to a person. Only damaged items can be paid automatically.
- **The agent** can read the order or the policy up to twice before choosing: ask, quote a policy or hand over. Quotes are word for word.
- **If Llama fails,** a small learned ranking chooses instead. Neither can propose a payout.
- **A crash does not lose a claim.** Progress is saved after each step and finished at the next start.

## Results

All scores here are on SYNTHETIC text written by Claude. Methods were chosen on validation, and each test set was run once.

### Policy search (test: 59 questions a policy covers)

| Method | Recall@1 (95%) | Recall@3 (95%) | Time |
|---|---|---|---|
| Keywords, TF-IDF (Phase 0) | 0.42 (0.29 to 0.53) | 0.61 (0.48 to 0.73) | 1 ms |
| Keywords, BM25 | 0.45 (0.32 to 0.58) | 0.60 (0.47 to 0.72) | under 1 ms |
| **By meaning (chosen)** | **0.71 (0.60 to 0.81)** | **0.84 (0.74 to 0.92)** | **27 ms** |
| Hybrid | 0.63 (0.50 to 0.74) | 0.78 (0.67 to 0.87) | 28 ms |
| By meaning, reranked | 0.73 (0.62 to 0.83) | 0.86 (0.76 to 0.94) | 129 ms |
| By meaning + reranker, fused | 0.69 (0.58 to 0.80) | 0.86 (0.76 to 0.94) | 395 ms |

Search by meaning won on validation (Recall@3 0.79). Reranking scored slightly higher on the test, well inside the uncertainty, and the choice was not changed after seeing it.

### Choosing the next step (test: 61 messages, 18 of which need a person)

| Planner | Right (95%) | Needed a person, did not get one | Median time |
|---|---|---|---|
| Llama, picks from a list | 51 of 61, 84% (72 to 92) | 0 of 18 | 497 ms |
| **Llama agent that can look things up (in the app)** | **52 of 61, 85% (74 to 93)** | **0 of 18** | 511 ms |
| Learned ranking (fallback) | 55 of 61, 90% (80 to 96) | 2 of 18 | 24 ms |

All three gave a valid plan every time, and all cost nothing per claim.

**We did not follow our own rule here.** The rule was: most accurate on validation and, within 3 points, the fastest. On validation both Llama versions got 33 of 36 (92%) and the ranking 32 of 36 (89%), so the rule picks the ranking. The app uses the agent because the ranking left 2 of 11 customers who needed a person waiting on validation, and Llama left none. That was decided before the test run, and the test agrees (2 of 18 against 0), but it is a departure and the numbers are too small to be sure.

**Honest reading:** the lookups add almost nothing. The agent used them twice in 61 messages. Its first version used Ollama's own tool calling and got 16 of 36 on validation. Offering the lookups as choices in a validated reply raised that to 33 of 36.

### Crashes

The app was stopped at each step in tests. Stopped after the evidence was read, a claim is finished on restart and paid once. Stopped earlier, or in the middle of a payment, it goes to a person.

## What does not work

- Search cannot tell when no policy covers a question. On the test, uncovered questions scored 0.40 to 0.65 and covered ones often scored lower. A customer may be quoted a section that does not answer them.
- Llama sends some customers to a person too early: 7 of 22 who could still have answered.
- The accident and packaging word lists will miss unusual wording. A missed one still needs every other check to pass.
- Claude wrote the policies, questions, messages and marks. No person has checked them, and no lawyer has reviewed the policies.

## Three concepts

**Embeddings.** A model turns a text into 384 numbers. Texts with similar meaning get similar numbers, so "the mangoes were rotten" lands near "perishable goods" with no word in common. Search is then finding the nearest numbers. See `src/adrian/knowledge/meaning.py`.

**Agent loop.** A plain LLM call answers once. An agent may first ask for a fact, see it, and then answer. Ours has a fixed limit of two lookups, and code checks each reply against a list of allowed steps. See `src/adrian/agent/tools.py`.

**Checkpoints.** After each step the state is written to disk. If the program dies, the next start reads the last state and continues. Payment is the dangerous step, so the order's single payment slot is taken first. See `finish_interrupted` in `src/adrian/agent/graph.py`.

## Interview questions

1. Reranking scored higher on the test. Why was search by meaning kept?
2. The learned ranking is more accurate and 20 times faster. Why does Llama still go first?
3. ADRIAN crashes just after the store pays a refund. What stops a second payment on restart?

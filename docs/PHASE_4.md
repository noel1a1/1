# Phase 4: Knowledge and agent

Status: **started 1 January 2027.**

## Goal

Handle every claim type in a conversation, quote the right policy, and survive a restart. Payouts still pass the rule checker, whatever the search or the LLM says.

## Steps

| # | Step | How it is judged | Needs |
|---|---|---|---|
| 1 | About 30 dated policy sections with exceptions that conflict | A contradictory file is refused | Done, draft |
| 2 | Compare keyword, dense, hybrid and reranked search | Recall@3 on marked questions, chosen on validation, test run once | Two models |
| 3 | The rule checker enforces the exceptions, then the app switches to the new policies | A test for each conflict | Step 2 |
| 4 | Every claim type gets its own evidence and questions | End-to-end scenarios | Step 3 |
| 5 | Llama calls read-only tools (order, policy, past claims) over several turns | Valid calls, wrong actions | Step 4 |
| 6 | Conversations are saved and resume after a restart | Stop the app mid-claim, start it, carry on | LangGraph's SQLite saver |
| 7 | Compare the LLM planner with a learned ranking | Accuracy, time, cost | Steps 4 and 5 |

## Limits on what the agent may do

- Tools the LLM can call only read. Refunds and replacements stay with plain code after the checker.
- Automatic payouts stay limited to damaged items. Wrong, defective, missing and overcharged claims get the right questions and evidence, then go to a person. Widening this is the owner's decision.

## Approved by the owner

| What | Size | Licence | Why |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | 134 MB | MIT | Turns text into numbers so that search works by meaning |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | 91 MB | Apache 2.0 | Reads the question and each candidate together, and reorders them |
| `langgraph-checkpoint-sqlite` | under 1 MB, plus three small libraries | MIT | Saves a conversation after each step |

Both models run on the CPU through Transformers, which is already installed.

## Results so far

### Policy library

33 sections in `config/policies/demokart_v2.yaml`: 12 are exceptions to another section, and one has two dated wordings. **The app does not use it yet.** The checker does not enforce the exceptions, so quoting them would promise rules ADRIAN does not follow. For example, spoiled food must be reported within 2 days, but the checker allows 7 for everything.

### Search

SYNTHETIC validation: 34 questions that a policy covers and 4 that none does. Claim type is left out, to test the search alone.

| Method | Recall@1 (95%) | Recall@3 (95%) | Uncovered questions left unanswered |
|---|---|---|---|
| Keywords (in the app) | 0.24 (0.09 to 0.38) | 0.40 (0.24 to 0.56) | 2 of 4 |

Keywords fail when the customer uses other words: "the mangoes were rotten" shares nothing with "perishable goods". The 65 test questions have not been used.

**Safety gap found and closed:** one question, "The power bank has puffed up", was not caught by the safety words. Puffed, swollen and bulging now are.

## Limits known in advance

- Claude wrote both the policies and the questions, so scores may flatter every method. No person has checked the marks.
- The policies are invented and have not been reviewed by a lawyer.

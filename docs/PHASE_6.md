# Phase 6: Integrations and learning

Status: **finished 1 January 2027.** No real Shopify store has been called. That needs the owner's account.

## What was built

| Part | Where |
|---|---|
| Shopify adapter: orders, refunds, photos | `src/adrian/integrations/shopify.py` |
| Time limits, retries, circuit breaker | `src/adrian/integrations/calls.py` |
| Signed messages from Shopify (webhooks) | `/webhooks/shopify/{company}` in `service/api.py` |
| Learning from confirmed cases | `src/adrian/models/learned_type.py` |
| Choosing or undoing a learned version | Manager console, "What ADRIAN learned" |

## Shopify

Written from Shopify's documentation for Admin API 2026-10, and tested against a pretend Shopify.

- **No real money.** The store must report itself as a development store, and each order must be marked as a test. Otherwise nothing is refunded.
- **The amount** is what Shopify itself says is refundable for that line. If it differs from the order ADRIAN decided on, nothing is paid.
- **No double refund.** Every refund carries a fixed key. When an answer is lost, the retry uses the same key.
- **Refunds made by staff in Shopify** arrive as a signed message and fill the order's one payment slot, so ADRIAN cannot pay again. Repeated messages change nothing.
- **Expired tokens** are renewed. After five failures in a row, calls stop for 30 seconds.
- **Replacements are left to people,** since Shopify offers no repeat-safe way to make one.

## Learning

When DistilBERT and Llama disagree, the claim normally goes to a person. A small model trained on claim types that reviewers confirmed may now side with one of the two. It cannot give a third answer, and the rule checker still decides everything.

Limits: at least 60 lessons, nobody supplies more than 70% of them, a fixed exam to pass, a manager to switch it on, and one click to go back. Lessons are stored as numbers, and are deleted when a customer is erased.

**Results, SYNTHETIC test claims (n=300), 96 lessons.** The 0.60 limit was chosen on validation. The test was run once.

| | Sure | Right when sure |
|---|---|---|
| Without learning | 207 | 200, 97% (95% interval 93 to 99) |
| With learning | 220 | 213, 97% (94 to 99) |

It settled 13 more claims and all 13 were right. With so few, the true rate could be as low as 75%.

**False feedback** (20 random tries each):

| Types changed | Passed the exam | Right when sure |
|---|---|---|
| 0% | 1 of 1 | 96.8% |
| 10% | 19 of 20 | 96.5% |
| 20% | 15 of 20 | 96.6% |
| 30% | 2 of 20 | 96.5% |
| 50% | 0 of 20 | 96.3% |

The last column shows what would happen if every version were used, even those that failed. Harm stays small because the learned model only speaks when the other two disagree, and only when it is confident.

## What does not work

- Nothing has been run against a real Shopify store.
- The gain from learning is small, and measured on synthetic claims whose labels were taken as the reviewers' answers.
- The exam is synthetic too, and the learned model scores only 70% on it alone.
- Random mistakes were tested. Two reviewers working together on purpose were not.
- Erasing a customer deletes their lesson, but a version already trained keeps its faint influence until the next training.

## Three concepts

**Idempotency key.** A label sent with a request, so that sending it twice has the effect of sending it once. If the answer to a refund is lost, ADRIAN cannot know whether it happened. With the same key it can simply ask again, and Shopify returns the first result. See `refund` in `shopify.py`.

**Circuit breaker.** When a service is down, every caller waiting for it makes things worse for both. After a few failures ADRIAN stops calling for a while, then tries once. See `Fuse` in `calls.py`.

**Learning gate.** A model that learns from people also learns their mistakes. So a new version never replaces the old one by itself. It must first pass an exam that its teachers cannot change. See `Teacher.train`.

## Interview questions

1. The refund request timed out. What are the possible states of the world, and what does ADRIAN do in each?
2. Why may the learned model only choose between the two existing answers?
3. Shopify keeps idempotency keys for 24 hours. What stops a double refund on day two?

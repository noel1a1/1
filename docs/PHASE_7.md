# Phase 7: Robustness and scale

Status: **finished 1 January 2027.**

## What was built

| Part | Where |
|---|---|
| Circuit breaker around Llama, shared by everything that uses it | `src/adrian/models/llama.py` |
| Time of every step, failures, drift and cost, with alerts | `src/adrian/service/monitor.py`, manager console |
| Backup and restore | `python -m adrian backup FILE`, `... restore FILE` |
| Load test with a killed worker | `evaluation/load_test.py` |
| Speed with the real models | `evaluation/real_speed.py` |

Workers without state, leases, retries with growing waits and the failed-job path came with Phase 5. The breaker for outside services came with Phase 6.

## Results, on one laptop

**Real models, SYNTHETIC claims (n=39, half with an undamaged catalogue photo), one worker:** median 0.69 s, 95% within 1.56 s. No claim had a recording, which adds time. Loading the models takes 15 s.

**ADRIAN's own machinery, on PostgreSQL, with the models replaced by a 0.25 s pause:**

| Test | Result |
|---|---|
| 1 worker | 3.1 claims a second |
| 4 workers | 11.8 a second, 3.8 times as many |
| Own cost per claim | 0.07 to 0.09 s |
| Web service, 200 claims with a photo, 30 at a time | 49 a second, 95% within 0.77 s, none refused |
| One of 4 workers killed midway | 200 of 200 finished, 200 orders paid, **0 paid twice** |

The lease was cut from 60 to 5 seconds for the killed worker, to keep the test short.

**Running cost:** no paid service is used. Electricity was not measured. A company that rents a computer can set its price per hour, and the console then shows the cost per claim.

## Alerts

The manager console compares the last 7 days with the 4 weeks before: slow messages, long waits, failures, a changed mix of claim types, and a changed share of claims ADRIAN is sure about. A shift must be larger than chance alone would give, so a quiet week raises no false alarm.

## Restoring a backup

A backup is always a little old. A refund made after it would be missing, and could be paid again. So restoring stops all automatic payouts until a manager has compared the records with the store. It also signs everyone out, and never writes over an existing database.

**Going back** to an older model version is one click for the learned part. For the other models and the code it means starting the earlier Git version. That was not rehearsed as a drill.

## What happens at 10 and 100 times the load

These are calculations from the numbers above, not measurements. Assume 1,000 claims a day now, with rush hours at five times the average.

| | 1,000 a day | 10,000 a day | 100,000 a day |
|---|---|---|---|
| Claims a second in a rush | 0.06 | 0.6 | 6 |
| Workers needed at 0.8 s a claim | 1 | 1, better 2 | 5, better 8 |
| What breaks first | Nothing | The reused-photo check | One GPU for Llama, then the photo check |

- **Reused photos.** Each claim compares its photo with every earlier one. That took 46 ms with 1,000 photos, 0.5 s with 10,000 and 2.6 s with 50,000. Beyond about 10,000 photos it needs a vector index in PostgreSQL (pgvector).
- **Llama** answers one request at a time on this GPU, so extra workers soon queue for it. The next step is a server that batches requests, such as vLLM, on a larger GPU.
- **Files** wait in the database until read. At 100 times the load they belong in object storage.
- **The queue table** handled about 12 claims a second here without trouble. It is not the first thing to replace.

## What does not work

- Everything ran on one computer. Workers on separate machines were not tried.
- Alerts appear on screen only. Nobody is sent a message.
- Drift was tested with made-up shifts. There is no real traffic to watch.

## Three concepts

**Drift.** A model is chosen on yesterday's claims. If a new product line brings new complaints, its measured accuracy no longer applies. Real answers arrive late, so ADRIAN watches what it can see at once: the mix of claims, and how often it is sure. See `shift` in `monitor.py`.

**Finding the slow part.** The first load test showed 1 request in 20 taking over 6 seconds. Two guesses about the database and the connections were wrong. A picture of every thread during the stall showed the test program itself waiting for the Windows registry. ADRIAN was fast all along. Measure before you fix.

**Horizontal scaling.** Work that keeps nothing in memory between jobs can be shared by adding workers. Four gave 3.8 times the speed, not 4, because they share one database.

## Interview questions

1. A worker is paused for two minutes, then wakes up holding a claim. What stops it from paying?
2. The drift alert fires, but the reviewers find no more mistakes than before. What do you do?
3. Why must a restore stop payouts, when every order already has only one payment slot?

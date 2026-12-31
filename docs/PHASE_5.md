# Phase 5: Product

Status: **finished 1 January 2027.**

## What was built

| Part | Where |
|---|---|
| Web service (FastAPI): sign-in, roles, limits, uploads | `src/adrian/service/api.py` |
| Workers and a job queue inside the database | `service/worker.py`, `storage/jobs.py` |
| Customer chat, reviewer queue, manager console (React, Next.js) | `web/app/` |
| Shadow mode and autonomy levels | `rules/autonomy.py`, `storage/control.py` |
| Policy simulator | `service/simulate.py` |
| Export, erasure and automatic removal of data | `service/privacy.py` |
| Two companies, DemoKart and Nestly | `config/companies/` |

`python -m adrian` starts everything. It uses one SQLite file, or PostgreSQL when `ADRIAN_DATABASE_URL` is set.

## How it behaves

- **A message is saved and queued at once,** and a worker handles it. If a worker dies, its lease runs out after a minute and another carries on from the last finished step. After four failed tries the claim goes to a person.
- **Levels:** in shadow, ADRIAN's answer is hidden from the reviewer until they decide, so agreement is measured fairly. At assist the reviewer sees it. Limited and full may pay.
- **Moving up** needs at least 30 reviewed proposals whose wrong rate is below 10% even at the unlucky end of the estimate, plus a manager. In practice that means 30 with no mistake. Moving down is automatic when the rate is surely above 5%.
- **The stop switch** is read when a claim is checked and again just before paying.
- **People pay through the same code as ADRIAN,** so an order is paid once whoever decides. Large amounts need a manager.
- **The audit log holds no customer words,** because it can never be edited. Words and photos stay with the case, where they can be erased.

DemoKart's damaged items start at level 3. That is a demo setting, not something ADRIAN earned.

## Checks

- 390 tests pass. The 227 that touch storage and the service also pass on a real PostgreSQL 16 or later.
- Stopped before or after every step, a claim is finished by another worker and paid once.
- In the running app with real models, claims took 1 to 2 seconds once loaded. The first took 31 seconds while the models started.

Running the real app found three bugs that tests had missed. Two programs creating the database at once crashed the worker. A dead worker was not noticed. A side question was answered with the wrong policy. All three now have tests.

## What does not work

- Docker Desktop on this computer does not start, because of a leftover file in its own folder, so the container setup has not been run here.
- There is no "forgot password", no sign-up and no user management screen. Accounts come from the demo file.
- A database from an older version is refused. There is no automatic migration.
- Browser voice recording was not tried with a real microphone.

## Three concepts

**Job lease.** A worker does not own a job, it borrows it for 60 seconds and keeps renewing. If it dies, the renewals stop and the job becomes free. A slow worker that lost its lease cannot mark the job done. See `Jobs.take` and `Jobs._mine`.

**Shadow mode.** A new system decides in private while people do the real work. Comparing the two shows how good it is before it can do harm. The reviewer must not see its answer first, or they will tend to agree with it. See `record` in `service/review.py`.

**Same-site requests.** A signed-in browser sends its cookie with every request, even one that another website triggers. ADRIAN's cookie is not sent from other sites, and each change needs a header that other sites cannot add. See `guard` in `api.py`.

## Interview questions

1. Why is the job queue a database table and not Redis or RabbitMQ? When would you switch?
2. Thirty reviews with one mistake is 97% right. Why may ADRIAN still not move up?
3. A customer asks to be erased, but the audit log cannot be changed. How are both possible?

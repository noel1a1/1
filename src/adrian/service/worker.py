"""Background worker: takes queued messages one at a time and lets ADRIAN handle them.

Workers keep nothing between jobs, so you can start as many as the computer can hold.
"""

import json
import logging
import socket
import threading
import time
import uuid

from adrian.agent.graph import Adrian
from adrian.domain.models import ClaimInput, ClaimResult
from adrian.service.monitor import FAILED
from adrian.service.privacy import remove_old
from adrian.storage.jobs import LEASE, Job, Jobs

log = logging.getLogger("adrian.worker")
SORRY = (
    "Something went wrong on our side, so a person will review your claim. "
    "You don't need to send it again."
)


class Worker:
    def __init__(self, jobs: Jobs, companies: dict[str, Adrian], beat: float = LEASE / 3):
        self.name = f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
        self._jobs, self._companies, self._beat = jobs, companies, beat

    def run_once(self) -> bool:
        """Handle one job if there is one."""
        job = self._jobs.take(self.name)
        if job is None:
            return False
        stop = threading.Event()
        beat = threading.Thread(target=self._keep_lease, args=(job, stop), daemon=True)
        beat.start()
        started = time.perf_counter()
        try:
            result = self._handle(job)
            self._measure(job, time.perf_counter() - started, result)
        except Exception as error:
            log.warning("failed case=%s error=%s", job.case_id, type(error).__name__)
            if self._jobs.failed(job, type(error).__name__):
                self._give_to_person(job, type(error).__name__)
                self._measure(job, time.perf_counter() - started, None)
        finally:
            stop.set()
            beat.join()
        return True

    def _measure(self, job: Job, seconds: float, result: ClaimResult | None) -> None:
        """For the manager's health figures. A failure here must not touch the claim."""
        action = result.action.value if result else FAILED
        steps = result.seconds if result else {}
        log.info(
            "company=%s case=%s job=%s action=%s seconds=%.2f steps=%s failures=%s",
            *(job.tenant_id, job.case_id, job.job_id, action, seconds, json.dumps(steps)),
            ",".join(result.failures) if result else "job",
        )
        evidence = result.evidence if result else None
        adrian, at = self._companies[job.tenant_id], time.time()
        need = adrian.p.company.thresholds.claim_type_confidence
        try:
            adrian.p.store.add_run(
                run_id=job.job_id,
                at=at,
                waited=max(0.0, at - seconds - job.created),
                seconds=seconds,
                steps=json.dumps(steps),
                action=action,
                claim_type=evidence.claim_type.value if evidence else "other",
                sure=bool(evidence and evidence.claim_confidence >= need),
                failures=json.dumps(result.failures if result else ["job"]),
            )
        except Exception as error:
            log.warning("figures not saved: %s", type(error).__name__)

    def _keep_lease(self, job: Job, stop: threading.Event) -> None:
        while not stop.wait(self._beat):
            try:
                if not self._jobs.renew(job):
                    return
            except Exception as error:
                log.warning("lease not renewed: %s", type(error).__name__)

    def _handle(self, job: Job) -> ClaimResult:
        adrian = self._companies[job.tenant_id]
        claim = ClaimInput(
            customer_id=job.customer_id,
            order_id=job.order_id,
            case_id=job.case_id,
            text=job.text,
            **job.files,
        )
        result = adrian.handle(claim, run=job.job_id)
        store = adrian.p.store
        if result.transcript:
            store.set_message_text(job.job_id, result.transcript)
        store.add_message(job.case_id, "adrian", result.reply, message_id=f"{job.job_id}-reply")
        if self._jobs.done(job):
            adrian.forget(job.job_id)
        return result

    def _give_to_person(self, job: Job, error: str) -> None:
        store = self._companies[job.tenant_id].p.store
        store.write_audit(job.case_id, "job_failed", {"error": error, "attempts": job.attempts})
        case = store.case(job.case_id)
        if case["status"] != "closed":
            if not case["complaint"]:
                store.save_case(
                    **{k: v for k, v in case.items() if k != "tenant_id"} | {"complaint": job.text}
                )
            store.move_case(job.case_id, case["status"], "with_person")
        store.add_message(job.case_id, "adrian", SORRY, message_id=f"{job.job_id}-reply")
        self._companies[job.tenant_id].forget(job.job_id)

    def _learn(self, adrian: Adrian) -> None:
        """Prepare a new version from confirmed cases. A manager decides whether it is used."""
        if adrian.p.teacher and adrian.p.teacher.collect():
            log.info("learning %s: %s", adrian.p.company.tenant_id, adrian.p.teacher.train()[1])

    def run_forever(self, stop: threading.Event, idle: float = 0.5) -> None:
        cleaned = 0.0
        while not stop.is_set():
            try:
                if time.time() - cleaned > 3600:
                    for adrian in self._companies.values():
                        remove_old(adrian.p.store, adrian.p.company.privacy.keep_days)
                        self._learn(adrian)
                    cleaned = time.time()
                if not self.run_once():
                    stop.wait(idle)
            except Exception:
                log.exception("the worker could not reach the queue")
                stop.wait(5)

"""How much ADRIAN's own machinery can take, and what happens when a worker is killed.

Run: uv run python -m evaluation.load_test      (about a minute, needs no models)

The models are replaced by a fixed pause, so this measures the web service, the queue and
PostgreSQL, not the models. For those see evaluation/real_speed.py. Everything runs on one
computer. The lease is cut from 60 to 5 seconds, so that a killed worker's claim is soon free.
"""

import multiprocessing as mp
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx
import pixeltable_pgserver
import sqlalchemy as sa

from adrian.agent.graph import Adrian, Parts
from adrian.agent.planner import HybridPlanner
from adrian.integrations.demo_store import DemoStore
from adrian.knowledge.search import PolicySearch
from adrian.service.intake import receive
from adrian.service.office import Office
from adrian.service.worker import Worker
from adrian.settings import ROOT, load_company
from adrian.storage import jobs as queue
from adrian.storage.accounts import Accounts
from adrian.storage.tables import connect
from evaluation.many_orders import PER_CUSTOMER, ManyOrders, meta, payments
from tests.conftest import (
    FakeBills,
    FakeClassifier,
    FakeLLM,
    FakeRisk,
    FakeSentiment,
    FakeSpeech,
    FakeVision,
    WordEmbedder,
    make_photo,
)

PAUSE = 0.25  # seconds the pretend models take
PORT = 8123
PASSWORD = "load-test-only"  # noqa: S105
TEXT = "My mug arrived broken, I want a refund"


class SlowClassifier(FakeClassifier):
    def predict(self, text):
        time.sleep(PAUSE)
        return self.result


class NoCopies:
    def describe(self, photo):
        return b""

    def is_copy(self, *_):
        return False


def open_office(url, count, engine=None):
    engine = engine or connect(url)
    return Office.open(load_company(), engine, ManyOrders("demokart", count, engine))


def work(url, count, ready, stop):
    queue.LEASE = 5.0
    office = open_office(url, count)
    company = office.company
    parts = Parts(
        company=company,
        store=office.store,
        shop=office.shop,
        control=office.control,
        speech=FakeSpeech(),
        classifier=SlowClassifier(),
        vision=FakeVision(),
        policies=PolicySearch(company.thresholds.policy_min_score, WordEmbedder()),
        planner=HybridPlanner(company, FakeLLM()),
        sentiment=FakeSentiment(),
        copies=NoCopies(),
        bills=FakeBills(),
        risk=FakeRisk(),
    )
    worker = Worker(office.jobs, {"demokart": Adrian(parts)}, beat=1)
    ready.wait()
    worker.run_forever(stop, idle=0.05)


def serve(url, count, port):
    import uvicorn

    from adrian.service.api import create_api

    office = open_office(url, count)
    api = create_api({"demokart": office}, Accounts(office.store.engine))
    uvicorn.run(api, host="127.0.0.1", port=port, log_level="error")


def drain(url, count, workers, kill_at=None):
    """Seconds until every queued claim is done."""
    ready, stop = mp.Barrier(workers + 1), mp.Event()
    crew = [mp.Process(target=work, args=(url, count, ready, stop)) for _ in range(workers)]
    for one in crew:
        one.start()
    ready.wait()
    started, jobs = time.perf_counter(), queue.Jobs(connect(url))
    killed = kill_at is None
    while (seen := jobs.counts())["queued"] + seen["running"]:
        if not killed and seen["done"] >= kill_at:
            crew[0].kill()
            killed = True
        time.sleep(0.1)
    took = time.perf_counter() - started
    stop.set()
    for one in crew:
        one.join(20)
    return took, seen


def paid(url):
    with connect(url).connect() as db:
        rows = db.execute(
            sa.select(payments.c.order_id, sa.func.count()).group_by(payments.c.order_id)
        ).all()
    return len(rows), sum(n > 1 for _, n in rows)


def through_the_web(url, count):
    """Every customer signs in and sends their claims, 30 at a time."""
    accounts, people = Accounts(connect(url)), count // PER_CUSTOMER
    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(
                lambda n: accounts.add("demokart", f"p{n}", "customer", PASSWORD, f"P-{n}"),
                range(people),
            )
        )
    server = mp.Process(target=serve, args=(url, count, PORT), daemon=True)
    server.start()
    base = f"http://127.0.0.1:{PORT}"
    end = time.time() + 60
    while time.time() < end:
        try:
            if httpx.get(f"{base}/ready").status_code == 200:
                break
        except httpx.TransportError:
            time.sleep(0.2)
    pictures = [make_photo(n) for n in range(count)]
    took, lock, clients = [], threading.Lock(), {}

    def sign_in(n):
        client = httpx.Client(base_url=base, headers={"X-ADRIAN": "1"}, timeout=60)
        form = {"company": "demokart", "name": f"p{n}", "password": PASSWORD}
        assert client.post("/api/sign-in", json=form).status_code == 200
        assert client.post("/api/notice").status_code == 200
        clients[n] = client

    def send(n):
        # The type is given because httpx would look it up in the Windows registry, and the first
        # look-up held 30 threads for 5 seconds.
        started = time.perf_counter()
        answer = clients[n // PER_CUSTOMER].post(
            "/api/claims",
            data={"order_id": f"L-{n}", "text": TEXT},
            files={"photo": ("p.jpg", pictures[n], "image/jpeg")},
        )
        with lock:
            took.append(time.perf_counter() - started)
        return answer.status_code

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(sign_in, range(people)))
    started = time.perf_counter()
    with ThreadPoolExecutor(30) as pool:
        codes = list(pool.map(send, range(count)))
    whole = time.perf_counter() - started
    server.kill()
    marks = statistics.quantiles(took, n=100)
    print(
        f"Web: {count} claims with a photo, 30 at a time: {count / whole:.0f} a second, half "
        f"within {marks[49] * 1000:.0f} ms, 95% within {marks[94] * 1000:.0f} ms, "
        f"refused {sum(c != 202 for c in codes)}"
    )


def main():
    server = pixeltable_pgserver.get_server(ROOT / "var" / "test-postgres")
    root = server.get_uri().replace("postgresql://", "postgresql+psycopg://")
    admin, made = sa.create_engine(root, isolation_level="AUTOCOMMIT"), []

    def fresh():
        name = f"load_{uuid.uuid4().hex[:8]}"
        with admin.connect() as db:
            db.execute(sa.text(f"CREATE DATABASE {name}"))
        made.append(name)
        url = sa.make_url(root).set(database=name).render_as_string(hide_password=False)
        meta.create_all(connect(url))
        return url

    try:
        for workers in (1, 4):
            url, count = fresh(), 30 * workers
            office = open_office(url, count)
            for n in range(count):
                customer, photo = f"P-{n // PER_CUSTOMER}", {"photo": make_photo(n)}
                receive(office, customer, f"L-{n}", TEXT, photo, None)
            took, _ = drain(url, count, workers)
            print(
                f"{workers} worker(s): {count} claims in {took:.1f} s, {count / took:.2f} a second,"
                f" {workers * took / count - PAUSE:.3f} s each on top of the models' {PAUSE} s"
            )
        url, count = fresh(), 200
        through_the_web(url, count)
        took, seen = drain(url, count, 4, kill_at=60)
        orders, twice = paid(url)
        print(
            f"One of 4 workers killed after 60 claims: {seen['done']:.0f} of {count} finished, "
            f"{seen['failed']:.0f} failed, in {took:.1f} s. Orders paid {orders}, "
            f"paid twice {twice}"
        )
    finally:
        with admin.connect() as db:
            for name in made:
                db.execute(sa.text(f"DROP DATABASE {name} WITH (FORCE)"))


if __name__ == "__main__":
    assert DemoStore.simulated
    main()

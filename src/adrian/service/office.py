"""One company as the web service sees it: its rules, records, shop, controls and jobs.

It loads no AI models, so web servers start fast and can run in any number.
"""

import hashlib
from dataclasses import dataclass
from datetime import date

import sqlalchemy as sa

from adrian.integrations.base import StoreAdapter
from adrian.settings import Company
from adrian.storage.control import Control
from adrian.storage.jobs import Jobs
from adrian.storage.store import Store


@dataclass(frozen=True)
class Office:
    company: Company
    store: Store
    shop: StoreAdapter
    control: Control
    jobs: Jobs

    @classmethod
    def open(cls, company: Company, engine: sa.Engine, shop: StoreAdapter) -> "Office":
        store = Store(engine, company.tenant_id)
        return cls(company, store, shop, Control(store, company), Jobs(engine))


def picked_for_check(case_id: str, share: float) -> bool:
    """A steady random pick: the same case always gets the same answer."""
    number = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4])
    return number / 2**32 < share


def today() -> date:
    return date.today()

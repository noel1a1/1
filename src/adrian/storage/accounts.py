"""Sign-in, sessions and request limits, shared by all companies."""

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import sqlalchemy as sa

from adrian.storage.tables import limits, sessions, users

SESSION_SECONDS = 8 * 3600
ROLES = ("customer", "reviewer", "manager")


@dataclass(frozen=True)
class User:
    tenant_id: str
    name: str
    role: str
    customer_id: str | None
    notice_accepted: str | None


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}${_scrypt(password, salt).hex()}"


def _matches(password: str, stored: str) -> bool:
    salt, known = stored.split("$")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)), bytes.fromhex(known))


_NOBODY = hash_password(secrets.token_hex())


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, engine: sa.Engine, clock=time.time):
        self._engine, self._clock = engine, clock

    def add(
        self, tenant_id: str, name: str, role: str, password: str, customer_id: str | None = None
    ) -> None:
        """Add the user if the name is free."""
        if role not in ROLES or (role == "customer") != bool(customer_id):
            raise ValueError("a customer needs a customer_id, and nobody else has one")
        if self._find(tenant_id, name) is None:
            with self._engine.begin() as db:
                db.execute(
                    sa.insert(users).values(
                        tenant_id=tenant_id,
                        name=name,
                        role=role,
                        customer_id=customer_id,
                        password=hash_password(password),
                    )
                )

    def _find(self, tenant_id: str, name: str):
        query = sa.select(users).where(users.c.tenant_id == tenant_id, users.c.name == name)
        with self._engine.connect() as db:
            return db.execute(query).mappings().first()

    def sign_in(self, tenant_id: str, name: str, password: str) -> str | None:
        """A new session token, or None. Takes as long whether or not the name exists."""
        row = self._find(tenant_id, name)
        right = _matches(password, row["password"] if row else _NOBODY)
        if not (row and right):
            return None
        token, at = secrets.token_urlsafe(32), self._clock()
        with self._engine.begin() as db:
            db.execute(sa.delete(sessions).where(sessions.c.expires < at))
            db.execute(
                sa.insert(sessions).values(
                    token_hash=_token_hash(token),  # a stolen database holds no usable token
                    tenant_id=tenant_id,
                    name=name,
                    expires=at + SESSION_SECONDS,
                )
            )
        return token

    def who(self, token: str | None) -> User | None:
        if not token:
            return None
        same = sa.and_(users.c.tenant_id == sessions.c.tenant_id, users.c.name == sessions.c.name)
        query = (
            sa.select(users)
            .join(sessions, same)
            .where(sessions.c.token_hash == _token_hash(token), sessions.c.expires > self._clock())
        )
        with self._engine.connect() as db:
            row = db.execute(query).mappings().first()
        return User(**{n: row[n] for n in User.__dataclass_fields__}) if row else None

    def sign_out(self, token: str) -> None:
        with self._engine.begin() as db:
            db.execute(sa.delete(sessions).where(sessions.c.token_hash == _token_hash(token)))

    def accept_notice(self, user: User, version: str) -> None:
        with self._engine.begin() as db:
            db.execute(
                sa.update(users)
                .where(users.c.tenant_id == user.tenant_id, users.c.name == user.name)
                .values(notice_accepted=f"{version} {datetime.now(UTC).isoformat()}")
            )

    def allow(self, key: str, most: int, seconds: int) -> bool:
        """Count this request. False once there were more than `most` in the time window."""
        window = int(self._clock() // seconds)
        same = sa.and_(limits.c.key == key, limits.c.window == window)
        with self._engine.begin() as db:
            db.execute(sa.delete(limits).where(limits.c.key == key, limits.c.window < window))
            if not db.execute(
                sa.update(limits).where(same).values(count=limits.c.count + 1)
            ).rowcount:
                try:
                    with db.begin_nested():
                        db.execute(sa.insert(limits).values(key=key, window=window, count=1))
                except sa.exc.IntegrityError:
                    db.execute(sa.update(limits).where(same).values(count=limits.c.count + 1))
            count = db.execute(sa.select(limits.c.count).where(same)).scalar_one()
        return count <= most

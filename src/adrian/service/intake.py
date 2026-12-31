"""Takes a customer's message, cleans it, and queues it for a worker."""

import uuid

from adrian.agent.graph import NOT_FOUND, OrderNotFound
from adrian.privacy.photos import BadPhoto, clean_photo
from adrian.privacy.redact import redact
from adrian.service.office import Office
from adrian.storage.store import new_case_id, now

MAX_TEXT, MAX_PHOTO, MAX_AUDIO = 2000, 10 * 1024 * 1024, 15 * 1024 * 1024
_SOUND = (
    b"RIFF",
    b"ID3",
    b"OggS",
    b"fLaC",
    b"\x1aE\xdf\xa3",
    b"\xff\xfb",
    b"\xff\xf3",
    b"\xff\xf1",
)


class BadUpload(ValueError):
    """The message can be shown to the customer."""


def _is_sound(data: bytes) -> bool:
    return data.startswith(_SOUND) or data[4:8] == b"ftyp"


def _clean(kind: str, data: bytes) -> bytes:
    """Check what the file really is. Photos are redrawn, which drops location and other details."""
    if len(data) > (MAX_AUDIO if kind == "audio" else MAX_PHOTO):
        raise BadUpload(f"That {kind} file is too large.")
    if kind == "audio":
        if not _is_sound(data):
            raise BadUpload("That recording is not in a format I can read.")
        return data
    try:
        return clean_photo(data)[1]
    except BadPhoto as error:
        raise BadUpload(f"The {kind} could not be opened. Please send a JPEG or PNG.") from error


def receive(
    office: Office,
    customer_id: str,
    order_id: str,
    text: str,
    files: dict[str, bytes],
    case_id: str | None,
) -> str:
    """Save the message and queue it. Returns the case number at once."""
    text = redact(text.strip())
    files = {kind: _clean(kind, data) for kind, data in files.items() if data}
    if len(text) > MAX_TEXT:
        raise BadUpload(f"Please keep the message under {MAX_TEXT} characters.")
    if not text and not files:
        raise BadUpload("Please write a message, record one, or add a photo.")
    order = office.shop.get_order(customer_id, order_id)
    earlier = office.store.get_case(case_id, customer_id) if case_id else None
    if order is None or (case_id and (earlier is None or earlier["order_id"] != order_id)):
        raise OrderNotFound(NOT_FOUND)
    if earlier and earlier["status"] == "closed":
        refused = any(
            r["event"] == "person_decision" and r["detail"]["action"] == "refuse"
            for r in office.store.read_audit(case_id)
        )
        if refused:
            office.store.move_case(case_id, "closed", "with_person")  # they asked us to look again
        else:
            case_id = None  # a new claim. The order can still be paid only once
    if not case_id:
        case_id = new_case_id()
        office.store.save_case(
            case_id=case_id,
            customer_id=customer_id,
            order_id=order_id,
            complaint="",
            photo_hash=None,
            questions_asked=0,
            status="waiting_for_customer",
            last_reply="",
            created_at=now(),
            closed_at=None,
            note="",
        )
    job_id = uuid.uuid4().hex
    office.store.add_message(case_id, "customer", text, ",".join(sorted(files)), message_id=job_id)
    office.jobs.add(office.company.tenant_id, customer_id, order_id, case_id, text, files, job_id)
    return case_id

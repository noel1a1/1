"""The one way ADRIAN talks to its local LLM: checked replies, few tries, and a circuit breaker.

Without the breaker, a hung Ollama would make every customer wait for the full time limit.
"""

import httpx

from adrian.integrations.calls import Fuse


def new_fuse() -> Fuse:
    return Fuse(failures=3, rest=60)


def ask(chat, messages, attempts: int, fuse: Fuse):
    """The first valid reply. Raises the last problem if there is none."""
    error: Exception | None = None
    for _ in range(attempts):
        fuse.check()
        try:
            reply = chat.invoke(messages)
        except (httpx.TransportError, ConnectionError) as caught:
            fuse.note(False)
            error = caught
            if isinstance(caught, httpx.TimeoutException):
                break  # trying again would double the customer's wait
            continue
        except Exception as caught:  # Ollama answered, but not with something usable
            fuse.note(True)
            error = caught
            continue
        fuse.note(True)
        if reply is not None:
            return reply
        error = ValueError("empty reply")
    raise error or ValueError("no reply")

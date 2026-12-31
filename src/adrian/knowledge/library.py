"""Loads the policy sections that apply on a given day, and refuses a file that contradicts itself.

A section can have several wordings over time. An exception names the section it overrides.
"""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    title: str
    text: str
    starts: date = Field(default=date.min, alias="from")
    ends: date = Field(default=date.max, alias="until")
    exception_to: str | None = None

    @property
    def version(self) -> str:
        return "1" if self.starts == date.min else self.starts.isoformat()


def load_sections(path: Path, on: date | None = None) -> list[Section]:
    """Every wording in the file, or only those that apply on one day."""
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))["sections"]
    sections = [Section.model_validate(row) for row in rows]
    ids = {s.id for s in sections}
    for s in sections:
        if s.starts > s.ends:
            raise ValueError(f"{s.id} ends before it starts")
        if s.exception_to and (s.exception_to not in ids or s.exception_to == s.id):
            raise ValueError(f"{s.id} is an exception to an unknown section")
    by_start = sorted(sections, key=lambda s: (s.id, s.starts))
    for first, second in zip(by_start, by_start[1:], strict=False):
        if first.id == second.id and second.starts <= first.ends:
            raise ValueError(f"{first.id} has two wordings on the same day")
    return [s for s in sections if on is None or s.starts <= on <= s.ends]

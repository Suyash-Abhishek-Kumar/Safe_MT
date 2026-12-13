"""Shared data types: spans, flags, severities and verifier reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """Severity levels from the critical-error rubric (proposal section 7).

    The rubric itself is still to be written by the team; until then the
    mapping from check to severity lives in ``configs/default.toml``.
    """

    MINOR = "minor"
    MAJOR = "major"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"minor": 1, "major": 2, "critical": 3}[self.value]


@dataclass(frozen=True)
class Span:
    """A character span ``text[start:end]`` in the source or the candidate."""

    start: int
    end: int
    text: str


@dataclass
class Flag:
    """One problem found by one verifier check."""

    check: str                      # e.g. "numbers", "script"
    category: str                   # e.g. "number_mismatch", "wrong_script"
    severity: Severity
    message: str
    source_spans: list[Span] = field(default_factory=list)
    target_spans: list[Span] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass
class VerifierReport:
    """All flags for one (source, candidate) pair."""

    source: str
    candidate: str
    src_lang: str
    tgt_lang: str
    flags: list[Flag] = field(default_factory=list)

    @property
    def is_critical(self) -> bool:
        """A sentence is critical if any critical-class check fires."""
        return any(f.severity is Severity.CRITICAL for f in self.flags)

    @property
    def max_severity(self) -> Severity | None:
        if not self.flags:
            return None
        return max((f.severity for f in self.flags), key=lambda s: s.rank)

    def by_check(self, check: str) -> list[Flag]:
        return [f for f in self.flags if f.check == check]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "candidate": self.candidate,
            "src_lang": self.src_lang,
            "tgt_lang": self.tgt_lang,
            "is_critical": self.is_critical,
            "max_severity": self.max_severity.value if self.max_severity else None,
            "flags": [f.to_dict() for f in self.flags],
        }

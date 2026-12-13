"""Runs every enabled check on a (source, candidate) pair."""

from __future__ import annotations

from typing import Any, Iterable

from safe_mt.types import VerifierReport
from safe_mt.verifier.base import Check


class Verifier:
    """Combine individual checks into one report per candidate."""

    def __init__(self, checks: Iterable[Check] | None = None, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.checks: list[Check] = list(checks) if checks is not None else []

    def verify(self, source: str, candidate: str, src_lang: str, tgt_lang: str) -> VerifierReport:
        report = VerifierReport(source, candidate, src_lang, tgt_lang)
        for check in self.checks:
            report.flags.extend(check.run(source, candidate, src_lang, tgt_lang))
        return report

    def verify_many(self, source: str, candidates: list[str], src_lang: str, tgt_lang: str) -> list[VerifierReport]:
        return [self.verify(source, c, src_lang, tgt_lang) for c in candidates]

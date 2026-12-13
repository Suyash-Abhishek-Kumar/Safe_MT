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

    @classmethod
    def default(cls, config: dict[str, Any] | None = None) -> "Verifier":
        """The Sprint 1 verifier: numbers plus the script and source-copy gate."""
        from safe_mt.verifier.numbers import NumberCheck
        from safe_mt.verifier.script import ScriptCheck

        config = config or {}
        vcfg = config.get("verifier", {})
        severities = vcfg.get("severity", {})
        scfg = vcfg.get("script", {})
        checks: list[Check] = [
            NumberCheck(severities),
            ScriptCheck(
                min_expected_script_share=scfg.get("min_expected_script_share", 0.5),
                max_latin_share=scfg.get("max_latin_share", 0.3),
                source_copy_threshold=scfg.get("source_copy_threshold", 0.5),
                severities=severities,
            ),
        ]
        return cls(checks, config)

    def verify(self, source: str, candidate: str, src_lang: str, tgt_lang: str) -> VerifierReport:
        report = VerifierReport(source, candidate, src_lang, tgt_lang)
        for check in self.checks:
            report.flags.extend(check.run(source, candidate, src_lang, tgt_lang))
        return report

    def verify_many(self, source: str, candidates: list[str], src_lang: str, tgt_lang: str) -> list[VerifierReport]:
        return [self.verify(source, c, src_lang, tgt_lang) for c in candidates]

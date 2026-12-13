"""S3 and S4: decide per sentence whether to accept, switch candidate or defer,
and select one candidate out of N.

Routing modes:
* ``use_verifier=False``: the QE-only baseline (defer when QE is low).
* ``use_verifier=True``: critical-error-aware routing (also defer, or switch,
  when the verifier flags something critical even if QE looks fine).

Selection modes for E5: ``qe_only``, ``qe_gate`` (reject critically flagged
candidates before taking the best QE) and ``random`` (control).
"""

from __future__ import annotations

import random as _random
from dataclasses import dataclass
from enum import Enum

from safe_mt.types import VerifierReport


class Decision(str, Enum):
    ACCEPT = "accept"   # the top-QE candidate is fine
    SWITCH = "switch"   # the top-QE candidate is flagged; a lower-ranked one passes
    DEFER = "defer"     # nothing passes; send to the large model


@dataclass
class RouteResult:
    decision: Decision
    chosen_index: int | None
    reason: str


def _passes(qe: float, report: VerifierReport | None, qe_threshold: float, use_verifier: bool) -> bool:
    if qe < qe_threshold:
        return False
    if use_verifier and report is not None and report.is_critical:
        return False
    return True


class Router:
    def __init__(self, qe_threshold: float = 0.75, use_verifier: bool = True):
        self.qe_threshold = qe_threshold
        self.use_verifier = use_verifier

    def route(self, qe_scores: list[float], reports: list[VerifierReport] | None = None) -> RouteResult:
        if not qe_scores:
            return RouteResult(Decision.DEFER, None, "no candidates")
        reports = reports or [None] * len(qe_scores)  # type: ignore[list-item]
        order = sorted(range(len(qe_scores)), key=lambda i: qe_scores[i], reverse=True)
        top = order[0]
        if _passes(qe_scores[top], reports[top], self.qe_threshold, self.use_verifier):
            return RouteResult(Decision.ACCEPT, top, "top QE candidate passes")
        for i in order[1:]:
            if _passes(qe_scores[i], reports[i], self.qe_threshold, self.use_verifier):
                return RouteResult(Decision.SWITCH, i, "top candidate failed; a lower-ranked one passes")
        why = "verifier flagged every candidate above the QE threshold" if self.use_verifier else "QE below threshold"
        return RouteResult(Decision.DEFER, None, why)


def select(qe_scores: list[float], reports: list[VerifierReport] | None = None,
           mode: str = "qe_gate", seed: int | None = None) -> int | None:
    """Pick one candidate index out of N (experiment E5)."""
    n = len(qe_scores)
    if n == 0:
        return None
    if mode == "random":
        return _random.Random(seed).randrange(n)
    order = sorted(range(n), key=lambda i: qe_scores[i], reverse=True)
    if mode == "qe_only":
        return order[0]
    if mode == "qe_gate":
        if reports is None:
            return order[0]
        for i in order:
            if not reports[i].is_critical:
                return i
        return order[0]  # every candidate is flagged: fall back to best QE
    raise ValueError(f"unknown selection mode: {mode}")

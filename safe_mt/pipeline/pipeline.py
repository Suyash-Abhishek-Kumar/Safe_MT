"""The two-stage Safe MT pipeline (proposal figure 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from safe_mt.pipeline.defer import LargeModel, NoLargeModel
from safe_mt.pipeline.qe import ConstantQE, QEScorer
from safe_mt.pipeline.router import Decision, RouteResult, Router
from safe_mt.pipeline.translate import Translator
from safe_mt.types import VerifierReport
from safe_mt.verifier import Verifier


@dataclass
class PipelineResult:
    source: str
    candidates: list[str]
    qe_scores: list[float]
    reports: list[VerifierReport]
    route: RouteResult
    output: str | None
    deferred_report: VerifierReport | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "candidates": [
                {"text": c, "qe": q, "report": r.to_dict()}
                for c, q, r in zip(self.candidates, self.qe_scores, self.reports)
            ],
            "decision": self.route.decision.value,
            "chosen_index": self.route.chosen_index,
            "reason": self.route.reason,
            "output": self.output,
            "deferred_report": self.deferred_report.to_dict() if self.deferred_report else None,
            "notes": self.notes,
        }


class SafeMTPipeline:
    def __init__(self, translator: Translator, verifier: Verifier | None = None,
                 qe: QEScorer | None = None, router: Router | None = None,
                 large_model: LargeModel | None = None):
        self.translator = translator
        self.verifier = verifier or Verifier()
        self.qe = qe or ConstantQE(1.0)
        self.router = router or Router()
        self.large_model = large_model or NoLargeModel()

    def run(self, source: str, src_lang: str, tgt_lang: str, n: int = 8) -> PipelineResult:
        candidates = self.translator.translate(source, src_lang, tgt_lang, n=n)
        qe_scores = self.qe.score(source, candidates, src_lang, tgt_lang)
        reports = self.verifier.verify_many(source, candidates, src_lang, tgt_lang)
        route = self.router.route(qe_scores, reports)
        result = PipelineResult(source, candidates, qe_scores, reports, route, output=None)
        if route.decision in (Decision.ACCEPT, Decision.SWITCH):
            result.output = candidates[route.chosen_index]  # type: ignore[index]
            return result
        try:
            retranslation = self.large_model.translate(source, src_lang, tgt_lang)
        except NotImplementedError:
            result.notes.append("deferral needed but no large model is configured; hand to a human reviewer")
            return result
        result.deferred_report = self.verifier.verify(source, retranslation, src_lang, tgt_lang)
        result.output = retranslation
        if result.deferred_report.is_critical:
            result.notes.append("large model output is still flagged; hand to a human reviewer")
        return result

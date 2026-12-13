"""Quality estimation (QE): a reference-free score for each candidate."""

from __future__ import annotations

from typing import Protocol


class QEScorer(Protocol):
    def score(self, source: str, candidates: list[str], src_lang: str, tgt_lang: str) -> list[float]:
        """Return one score per candidate; higher is better, roughly 0 to 1."""
        ...


class ConstantQE:
    """Gives every candidate the same score. For tests and model-free demos."""

    def __init__(self, value: float = 1.0):
        self.value = value

    def score(self, source: str, candidates: list[str], src_lang: str, tgt_lang: str) -> list[float]:
        return [self.value] * len(candidates)


class FixedQE:
    """Returns pre-set scores, in candidate order. For tests."""

    def __init__(self, scores: list[float]):
        self.scores = list(scores)

    def score(self, source: str, candidates: list[str], src_lang: str, tgt_lang: str) -> list[float]:
        return self.scores[: len(candidates)]


class CometKiwiQE:
    """COMET-Kiwi via ``unbabel-comet``. Not exercised in CI.

    The default model is gated on Hugging Face and licensed for
    non-commercial use; accept its terms on the model page first.
    """

    def __init__(self, model_name: str = "Unbabel/wmt22-cometkiwi-da", batch_size: int = 16, gpus: int = 1):
        from comet import download_model, load_from_checkpoint  # lazy import

        self.model = load_from_checkpoint(download_model(model_name))
        self.batch_size = batch_size
        self.gpus = gpus

    def score(self, source: str, candidates: list[str], src_lang: str, tgt_lang: str) -> list[float]:
        data = [{"src": source, "mt": c} for c in candidates]
        out = self.model.predict(data, batch_size=self.batch_size, gpus=self.gpus)
        return list(out.scores)

"""Deferral: a larger LLM retranslates a risky sentence, which is then checked again."""

from __future__ import annotations

from typing import Protocol


class LargeModel(Protocol):
    def translate(self, source: str, src_lang: str, tgt_lang: str) -> str:
        ...


class NoLargeModel:
    """Used until the 7B to 9B quantised model is wired (Week 1 speed test)."""

    def translate(self, source: str, src_lang: str, tgt_lang: str) -> str:
        raise NotImplementedError("No large model configured yet.")

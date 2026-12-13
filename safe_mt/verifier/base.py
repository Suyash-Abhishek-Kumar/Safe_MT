"""The interface every verifier check implements."""

from __future__ import annotations

from typing import Protocol

from safe_mt.types import Flag


class Check(Protocol):
    """A single critical-content check (numbers, script, names, ...)."""

    name: str

    def run(self, source: str, candidate: str, src_lang: str, tgt_lang: str) -> list[Flag]:
        ...

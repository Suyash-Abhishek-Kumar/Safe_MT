"""chrF++ with sacrebleu (chrF with word bigrams, ``word_order=2``).

The plan's baseline metric. Scores are on a 0 to 100 scale. Tokenisation is
character based, so it works for Hindi and Tamil without extra tools.
"""

from __future__ import annotations


def _chrf():
    try:
        from sacrebleu.metrics import CHRF
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise ImportError("chrF++ needs sacrebleu: pip install -r requirements.txt") from exc
    return CHRF(word_order=2)


def corpus_chrfpp(hypotheses: list[str], references: list[str]) -> float:
    """Corpus-level chrF++ of one output per sentence against one reference each."""
    if len(hypotheses) != len(references):
        raise ValueError("need exactly one reference per hypothesis")
    if not hypotheses:
        return float("nan")
    return round(_chrf().corpus_score(hypotheses, [references]).score, 2)


def sentence_chrfpp(hypothesis: str, reference: str) -> float:
    return round(_chrf().sentence_score(hypothesis, [reference]).score, 2)


def signature() -> str:
    """sacrebleu's signature string, to report with the numbers."""
    m = _chrf()
    m.corpus_score(["a"], [["a"]])
    return str(m.get_signature())

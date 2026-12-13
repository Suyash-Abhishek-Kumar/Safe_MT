"""Script and language gate, and source-copy check (proposal section 7).

* ``empty_output``: the candidate is empty.
* ``wrong_script``: too few of the candidate's letters are in the target
  language's script (Hindi: Devanagari, Tamil: Tamil, English: Latin).
* ``foreign_script_span``: runs of letters in some other non-Latin script
  (Devanagari inside Tamil output, Bengali inside Hindi output, ...).
* ``latin_span``: a large share of Latin letters inside Hindi or Tamil output.
  Minor by default, because code-mixing and English names are often legitimate.
* ``source_copy``: most of the candidate's words are copied from the source.

Limits: a Unicode script check cannot tell Hindi from Marathi or Nepali
(all Devanagari). A language-ID model can be plugged in through
``language_id`` (for example GlotLID or IndicLID); none is wired yet.
"""

from __future__ import annotations

import unicodedata
from typing import Callable

from safe_mt.types import Flag, Severity, Span
from safe_mt.verifier.numbers import tokenize

EXPECTED_SCRIPT = {"hi": "DEVANAGARI", "ta": "TAMIL", "en": "LATIN"}


def char_script(ch: str) -> str | None:
    """Script of a letter or combining mark, from its Unicode name; None otherwise.

    Digits and punctuation return None, so they never count for or against a
    script (Devanagari digits in Tamil output are left to the number check).
    """
    cat = unicodedata.category(ch)
    if not (cat.startswith("L") or cat in ("Mn", "Mc")):
        return None
    name = unicodedata.name(ch, "")
    if not name:
        return None
    return name.split(" ")[0]


def script_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ch in text:
        s = char_script(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    return counts


def script_runs(text: str) -> list[tuple[str, Span]]:
    """Maximal runs of one script; spaces and punctuation between words of the
    same script are kept inside the run."""
    runs: list[tuple[str, Span]] = []
    cur_script: str | None = None
    start = end = 0
    for i, ch in enumerate(text):
        s = char_script(ch)
        if s is None:
            continue
        if s == cur_script:
            end = i + 1
            continue
        if cur_script is not None:
            runs.append((cur_script, Span(start, end, text[start:end])))
        cur_script, start, end = s, i, i + 1
    if cur_script is not None:
        runs.append((cur_script, Span(start, end, text[start:end])))
    return runs


def _content_words(text: str) -> list[tuple[str, Span]]:
    """Word tokens of 2+ characters that are not numbers, lower-cased."""
    words = []
    for tok in tokenize(text):
        if tok.kind != "word" or len(tok.text) < 2:
            continue
        words.append((unicodedata.normalize("NFC", tok.text).lower(), Span(tok.start, tok.end, tok.text)))
    return words


class ScriptCheck:
    name = "script"

    def __init__(self, min_expected_script_share: float = 0.5, max_latin_share: float = 0.3,
                 source_copy_threshold: float = 0.5, severities: dict[str, str] | None = None,
                 language_id: Callable[[str], str] | None = None):
        self.min_expected_script_share = min_expected_script_share
        self.max_latin_share = max_latin_share
        self.source_copy_threshold = source_copy_threshold
        self.language_id = language_id
        sev = {"wrong_script": "critical", "empty_output": "critical", "source_copy": "critical",
               "foreign_script_span": "major", "latin_span": "minor", "wrong_language": "critical"}
        sev.update({k: v for k, v in (severities or {}).items() if k in sev})
        self.severity = {k: Severity(v) for k, v in sev.items()}

    # -- individual checks ------------------------------------------------

    def _script_flags(self, candidate: str, tgt_lang: str) -> list[Flag]:
        expected = EXPECTED_SCRIPT.get(tgt_lang)
        counts = script_counts(candidate)
        total = sum(counts.values())
        if expected is None or total == 0:
            return []
        share = counts.get(expected, 0) / total
        runs = script_runs(candidate)
        details = {"expected_script": expected, "script_counts": counts, "expected_share": round(share, 3)}
        if share < self.min_expected_script_share:
            spans = [sp for s, sp in runs if s != expected]
            main = max(counts, key=counts.get)
            return [Flag(self.name, "wrong_script", self.severity["wrong_script"],
                         f"only {share:.0%} of the letters are {expected}; the output is mostly {main}",
                         [], spans, details)]
        flags = []
        foreign = [sp for s, sp in runs if s not in (expected, "LATIN")]
        if foreign:
            flags.append(Flag(self.name, "foreign_script_span", self.severity["foreign_script_span"],
                              f"{len(foreign)} span(s) in a script other than {expected} or Latin",
                              [], foreign, details))
        if expected != "LATIN":
            latin_share = counts.get("LATIN", 0) / total
            if latin_share > self.max_latin_share:
                latin = [sp for s, sp in runs if s == "LATIN"]
                flags.append(Flag(self.name, "latin_span", self.severity["latin_span"],
                                  f"{latin_share:.0%} of the letters are Latin: untranslated text or code-mixing",
                                  [], latin, {**details, "latin_share": round(latin_share, 3)}))
        return flags

    def _copy_flags(self, source: str, candidate: str, src_lang: str, tgt_lang: str) -> list[Flag]:
        if src_lang == tgt_lang:
            return []
        cand_words = _content_words(candidate)
        if not cand_words:
            return []
        src_words = {w for w, _ in _content_words(source)}
        copied = [(w, sp) for w, sp in cand_words if w in src_words]
        ratio = len(copied) / len(cand_words)
        if ratio < self.source_copy_threshold:
            return []
        return [Flag(self.name, "source_copy", self.severity["source_copy"],
                     f"{ratio:.0%} of the candidate's words are copied from the source",
                     [], [sp for _, sp in copied], {"copy_ratio": round(ratio, 3)})]

    # -- entry point ----------------------------------------------------------

    def run(self, source: str, candidate: str, src_lang: str, tgt_lang: str) -> list[Flag]:
        if not candidate.strip():
            if source.strip():
                return [Flag(self.name, "empty_output", self.severity["empty_output"],
                             "the candidate is empty")]
            return []
        flags = self._script_flags(candidate, tgt_lang)
        flags += self._copy_flags(source, candidate, src_lang, tgt_lang)
        if self.language_id is not None:
            lang = self.language_id(candidate)
            if lang and lang != tgt_lang:
                flags.append(Flag(self.name, "wrong_language", self.severity["wrong_language"],
                                  f"language ID says '{lang}', expected '{tgt_lang}'",
                                  [], [], {"predicted_language": lang}))
        return flags

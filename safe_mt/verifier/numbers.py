"""Number check (proposal section 7, first row).

Extracts every number from the source and the candidate, in any digit system
(Western 0-9, Devanagari ०-९, Tamil ௦-௯) or written as words in English,
Hindi or Tamil, including lakh and crore and Indian digit grouping
(1,00,000). Values are compared exactly (as fractions), so "2.5 crore",
"ढाई करोड़", "25 million" and "இரண்டரை கோடி" are all 25,000,000.

Each source number with no equal number in the candidate, and each candidate
number with no equal number in the source, becomes a flag with its spans.

Known gaps (later sprints): ordinals, dates and times as one unit, units and
currency, number words with case endings (Tamil ஐந்தை, பத்தில்), Tamil
numerals ௰ ௱ ௲, words like "dozen" or "half", and vague plurals (हज़ारों).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from safe_mt.types import Flag, Severity, Span
from safe_mt.verifier.lexicons import Item, lookup

DIGITS = "0-9०-९௦-௯"
# Letters of the scripts we read words in (digits excluded on purpose).
LETTERS = (
    "A-Za-zÀ-ɏ"          # Latin
    "ऀ-ॣ॰-ॿ"   # Devanagari without its digits
    "஀-௥௰-௿"   # Tamil without its digits
    "‌‍"                 # zero-width (non-)joiner
)
TOKEN_RE = re.compile(
    rf"(?P<num>[{DIGITS}]+(?:,[{DIGITS}]+)*(?:\.[{DIGITS}]+)?)"
    rf"|(?P<word>[{LETTERS}]+)"
    rf"|(?P<other>\S)"
)

WESTERN_GROUPING = re.compile(r"^\d{1,3}(?:,\d{3})+$")
INDIAN_GROUPING = re.compile(r"^\d{1,2}(?:,\d{2})*,\d{3}$")

CONNECTORS = {"and"}


def to_ascii_digits(s: str) -> str:
    """Map Devanagari and Tamil digits to 0-9; leave other characters alone."""
    out = []
    for ch in s:
        if ch.isdigit():
            out.append(str(unicodedata.digit(ch)))
        else:
            out.append(ch)
    return "".join(out)


@dataclass
class Token:
    text: str
    start: int
    end: int
    kind: str  # "num", "word", "other"


def tokenize(text: str) -> list[Token]:
    text = unicodedata.normalize("NFC", text)
    tokens = []
    for m in TOKEN_RE.finditer(text):
        kind = m.lastgroup or "other"
        tokens.append(Token(m.group(), m.start(), m.end(), kind))
    return tokens


def parse_digit_literal(tok: Token) -> list[tuple[Fraction, int, int, str]]:
    """Parse "2,500", "1,00,000", "२.५", "௨௫" into (value, start, end, text).

    Commas count as digit grouping only if they follow the Western (1,000,000)
    or Indian (10,00,000) pattern; otherwise they separate a list ("1,2,3").
    """
    ascii_text = to_ascii_digits(tok.text)
    int_part, _, frac_part = ascii_text.partition(".")
    if "," not in int_part or WESTERN_GROUPING.match(int_part) or INDIAN_GROUPING.match(int_part):
        value = Fraction(int_part.replace(",", "") + ("." + frac_part if frac_part else ""))
        return [(value, tok.start, tok.end, tok.text)]
    # A list of numbers: split at each comma, keep each piece's own span.
    parts = []
    pos = tok.start
    pieces = tok.text.split(",")
    for i, piece in enumerate(pieces):
        a = to_ascii_digits(piece)
        parts.append((Fraction(a), pos, pos + len(piece), piece))
        pos += len(piece) + 1
    return parts


@dataclass
class NumberMention:
    value: Fraction
    start: int
    end: int
    text: str
    weak: bool = False  # a lone word that is often not a number (एक, दो, ஆறு)

    @property
    def span(self) -> Span:
        return Span(self.start, self.end, self.text)

    def display(self) -> str:
        return format_value(self.value)


def format_value(v: Fraction) -> str:
    if v.denominator == 1:
        return str(v.numerator)
    s = f"{float(v):.6f}".rstrip("0").rstrip(".")
    return s


@dataclass
class _Unit:
    """One parsed item with the token it came from."""

    item: Item
    start: int
    end: int
    is_digit: bool


def _mergeable(current: Fraction, v: Fraction) -> bool:
    """Can ``v`` be added to ``current`` as a lower place value?

    20 + 5 (twenty five, இருபத்து ஐந்து), 300 + 20 (तीन सौ बीस), but not 2 + 3.
    """
    if current <= v or v.denominator != 1 or current.denominator != 1:
        return False
    places = 10 ** len(str(int(v)))
    return int(current) % places == 0


def _units_from_tokens(text: str, tokens: list[Token]) -> list[_Unit | None]:
    """Turn tokens into number units; ``None`` marks a break between numbers."""
    units: list[_Unit | None] = []
    for i, tok in enumerate(tokens):
        if tok.kind == "num":
            parts = parse_digit_literal(tok)
            for value, s, e, _ in parts:
                units.append(_Unit(Item("num", value), s, e, True))
                if len(parts) > 1:  # "1,2,3" is a list: keep the numbers apart
                    units.append(None)
            continue
        if tok.kind == "word":
            items = lookup(tok.text)
            if items:
                for it in items:
                    units.append(_Unit(it, tok.start, tok.end, False))
                continue
            if tok.text.lower() in CONNECTORS:
                units.append(_Unit(Item("and", Fraction(0)), tok.start, tok.end, False))
                continue
        if (tok.text == "-" and 0 < i < len(tokens) - 1
                and tokens[i - 1].kind == "word" and lookup(tokens[i - 1].text)
                and tokens[i + 1].kind == "word" and lookup(tokens[i + 1].text)):
            continue  # "twenty-five"
        units.append(None)
    return units


def extract_numbers(text: str) -> list[NumberMention]:
    """Find every number in ``text``, as digits or words, with its value and span."""
    text = unicodedata.normalize("NFC", text)
    units = _units_from_tokens(text, tokenize(text))
    mentions: list[NumberMention] = []

    total = Fraction(0)
    current: Fraction | None = None
    last_scale: Fraction | None = None
    pending_mod: Fraction | None = None
    used: list[_Unit] = []
    prev: _Unit | None = None

    def flush() -> None:
        nonlocal total, current, last_scale, pending_mod, used, prev
        has_value = current is not None or total != 0 or any(
            u.item.kind in ("num", "scale", "hundred") for u in used)
        if used and has_value:
            value = total + (current or 0)
            real = [u for u in used if u.item.kind != "and"]
            while used and used[-1].item.kind in ("and", "mod"):
                used.pop()
            start, end = used[0].start, used[-1].end
            weak = len(real) == 1 and real[0].item.weak
            mentions.append(NumberMention(value, start, end, text[start:end], weak))
        total, current, last_scale, pending_mod, used, prev = Fraction(0), None, None, None, [], None

    def next_kind(idx: int) -> str | None:
        j = idx + 1
        if j < len(units) and units[j] is not None:
            return units[j].item.kind  # type: ignore[union-attr]
        return None

    for idx, u in enumerate(units):
        if u is None:
            flush()
            continue
        kind, v = u.item.kind, u.item.value

        if kind == "and":
            # "two hundred and fifty": only a connector inside a number.
            if used and next_kind(idx) == "num":
                used.append(u)
            else:
                flush()
            prev = u
            continue

        if kind == "mod":
            if current is not None:
                flush()
            pending_mod = v
            used.append(u)
            prev = u
            continue

        if kind == "num":
            if pending_mod is not None:
                v = v + pending_mod
                pending_mod = None
            if current is None:
                if total != 0 and last_scale is not None:
                    # After a scale word, continue only if this is a word, or a
                    # digit literal followed by a smaller scale ("1 crore 5 lakh").
                    continues = v < last_scale and (
                        not u.is_digit or next_kind(idx) in ("scale", "hundred"))
                    if not continues:
                        flush()
                elif used and prev is not None and prev.is_digit and u.is_digit:
                    flush()
                current = v
            elif (not u.is_digit and prev is not None and not prev.is_digit
                  and _mergeable(current, v)):
                current += v
            else:
                flush()
                current = v
            used.append(u)
            prev = u
            continue

        if kind == "hundred":
            base = current if current is not None else Fraction(1)
            if pending_mod is not None and current is None:
                base = 1 + pending_mod
                pending_mod = None
            current = base * 100
            used.append(u)
            prev = u
            continue

        if kind == "scale":
            if current is None and pending_mod is None:
                if total != 0 and last_scale is not None and v > last_scale:
                    # "दस हज़ार करोड़" = 10,000 crore
                    total *= v
                    last_scale = v
                    used.append(u)
                    prev = u
                    continue
                if u.item.needs_number:
                    flush()
                    continue
            base = current if current is not None else Fraction(1)
            if pending_mod is not None:  # सवा लाख = 1.25 lakh
                base = (current or 1) + pending_mod
                pending_mod = None
            total += base * v
            current = None
            last_scale = v
            used.append(u)
            prev = u
            continue

    flush()
    return mentions


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

@dataclass
class NumberComparison:
    matched: list[tuple[NumberMention, NumberMention]]
    mismatched: list[tuple[NumberMention, NumberMention]]
    omitted: list[NumberMention]   # in source, nothing in candidate
    added: list[NumberMention]     # in candidate, nothing in source


def compare_numbers(src: list[NumberMention], tgt: list[NumberMention]) -> NumberComparison:
    """Match numbers by value, then pair what is left over in order.

    Weak mentions (a lone एक, दो, ஒரு, ஆறு, "one") can match, and can pair
    with a strong leftover on the other side, but never raise a flag alone.
    """
    tgt_left = list(tgt)
    matched: list[tuple[NumberMention, NumberMention]] = []
    src_left: list[NumberMention] = []
    # Strong source numbers pick first, preferring strong target numbers.
    order = sorted(range(len(src)), key=lambda i: src[i].weak)
    chosen: dict[int, NumberMention] = {}
    for i in order:
        s = src[i]
        cands = [t for t in tgt_left if t.value == s.value]
        if cands:
            t = min(cands, key=lambda t: t.weak)
            tgt_left.remove(t)
            chosen[i] = t
    for i, s in enumerate(src):
        if i in chosen:
            matched.append((s, chosen[i]))
        else:
            src_left.append(s)

    strong_src = [s for s in src_left if not s.weak]
    strong_tgt = [t for t in tgt_left if not t.weak]
    weak_src = [s for s in src_left if s.weak]
    weak_tgt = [t for t in tgt_left if t.weak]

    mismatched = []
    while strong_src and strong_tgt:
        mismatched.append((strong_src.pop(0), strong_tgt.pop(0)))
    # A strong number replaced by a weak word (5 -> ஆறு "six/river") is still a change.
    while strong_src and weak_tgt:
        mismatched.append((strong_src.pop(0), weak_tgt.pop(0)))
    while strong_tgt and weak_src:
        mismatched.append((weak_src.pop(0), strong_tgt.pop(0)))
    mismatched.sort(key=lambda p: p[0].start)
    return NumberComparison(matched, mismatched, strong_src, strong_tgt)


def _scale_note(a: Fraction, b: Fraction) -> str | None:
    """Spot errors off by a power of ten, typical of lakh/crore/million mix-ups."""
    if a == 0 or b == 0:
        return None
    ratio = max(a, b) / min(a, b)
    for k in range(1, 10):
        if ratio == 10 ** k:
            return f"off by a factor of 10^{k} (possible lakh/crore/million or digit-grouping error)"
    return None


class NumberCheck:
    """Compare numbers between source and candidate."""

    name = "numbers"

    def __init__(self, severities: dict[str, str] | None = None):
        sev = {"number_mismatch": "critical", "number_omitted": "major", "number_added": "major"}
        sev.update({k: v for k, v in (severities or {}).items() if k in sev})
        self.severity = {k: Severity(v) for k, v in sev.items()}

    def run(self, source: str, candidate: str, src_lang: str, tgt_lang: str) -> list[Flag]:
        src_nums = extract_numbers(source)
        tgt_nums = extract_numbers(candidate)
        cmp = compare_numbers(src_nums, tgt_nums)
        flags: list[Flag] = []
        for s, t in cmp.mismatched:
            details: dict[str, Any] = {"source_value": s.display(), "target_value": t.display()}
            note = _scale_note(s.value, t.value)
            if note:
                details["note"] = note
            flags.append(Flag(
                self.name, "number_mismatch", self.severity["number_mismatch"],
                f"source has {s.display()} ('{s.text}') but the candidate has {t.display()} ('{t.text}')",
                [s.span], [t.span], details))
        for s in cmp.omitted:
            flags.append(Flag(
                self.name, "number_omitted", self.severity["number_omitted"],
                f"source number {s.display()} ('{s.text}') is missing from the candidate",
                [s.span], [], {"source_value": s.display()}))
        for t in cmp.added:
            flags.append(Flag(
                self.name, "number_added", self.severity["number_added"],
                f"candidate has {t.display()} ('{t.text}'), which is not in the source",
                [], [t.span], {"target_value": t.display()}))
        return flags

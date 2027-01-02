"""Pick source sentences and split them into dev and test, reproducibly.

Proposal sections 9 and 10.1: source sentences are chosen for dense critical
content (numbers, dates, names, negation), the pool mixes benchmarks
(FLORES+, IN22) with fresh public text, rules and thresholds are tuned on dev
only, and the test split is run once.

How a split is picked (all of it is deterministic for a given seed and pool):

1. Read every pool file (JSON lines with ``id``, ``source`` and optional
   ``refs``). Keep sentences within the word limits, drop exact duplicates
   (after normalising case and spaces) and, with ``require_refs``, sentences
   without a Hindi and a Tamil reference.
2. Tag each English source with the kinds of critical content it holds:
   ``number``, ``date``, ``name``, ``negation`` and ``unit`` (unit or
   currency). The number tagger is the verifier's own extractor, so "2.5
   million" and "five" count. The rest are small English patterns; they are
   a selection heuristic, not part of the verifier.
3. A sentence with at least ``min_kinds`` kinds is *dense*. A sentence with
   none is a *control*: controls let us measure the verifier's false alarms.
4. Every sentence gets a random key, sha256(seed, id), so the order does not
   depend on file order or on Python's hash seed. Dense sentences are taken
   round-robin across strata (pool name x rarest kind present), in key order
   within each stratum, so no single source or kind swamps the set. Controls
   are taken the same way, up to ``control_share`` of the total.
5. Within each stratum the chosen sentences are split between test and dev
   in proportion to the requested sizes, again in key order, so dev and test
   have the same mix.

The manifest records the seed, the settings, a sha256 of every pool file and,
for each chosen sentence, its id, pool, split, kinds and a sha256 of its
source text. It holds no sentence text, so it can be committed even when the
pool's licence forbids redistribution (FLORES+). ``verify_manifest`` rebuilds
the split from the manifest and the pool files and fails if any sentence
changed.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from safe_mt.verifier.numbers import extract_numbers

MANIFEST_VERSION = 1
KINDS = ("number", "date", "name", "negation", "unit")

MONTHS = ("january february march april may june july august september october "
          "november december jan feb mar apr jun jul aug sep sept oct nov dec").split()
WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()

DATE_RE = re.compile(
    r"\b(?:" + "|".join(MONTHS + WEEKDAYS) + r")\b\.?"
    r"|\b(?:1[5-9]|20)\d{2}s?\b"                       # a year such as 1998 or 2020s
    r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"              # 12/03/2021
    r"|\b\d{1,2}(?:st|nd|rd|th)\b"                     # 3rd
    r"|\b(?:yesterday|today|tomorrow|tonight)\b"
    r"|\b\d{1,2}(?::\d{2})?\s?(?:a\.?m\.?|p\.?m\.?)(?!\w)|\b\d{1,2}:\d{2}\b",
    re.IGNORECASE,
)
# "May" and "March" are also ordinary words; only count them next to a digit.
AMBIGUOUS_MONTHS = {"may", "march"}

NEGATION_RE = re.compile(
    r"\b(?:not|no|never|none|nor|neither|nobody|nothing|nowhere|without|cannot)\b|n't\b",
    re.IGNORECASE,
)

UNIT_RE = re.compile(
    r"[$€£¥₹%]"
    r"|\b(?:rs|inr|usd|eur|rupees?|paise|dollars?|euros?|pounds?|yen|percent|per\s?cent"
    r"|km|kms|kilomet(?:er|re)s?|met(?:er|re)s?|cm|mm|miles?|feet|foot|inch(?:es)?"
    r"|kg|kgs|kilograms?|grams?|g|mg|tonnes?|tons?|lbs?|litres?|liters?|ml"
    r"|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|months?|years?"
    r"|degrees?|°[cf]?|celsius|fahrenheit|mph|kmph|km/h|acres?|hectares?|sq)\b",
    re.IGNORECASE,
)
# Time and length words only count as a unit when a number is in the sentence.
UNIT_NEEDS_NUMBER = re.compile(
    r"^(?:hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|months?|years?|g|sq|feet|foot)$",
    re.IGNORECASE,
)

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’.-]*")
# Capitalised words that are not names.
NOT_NAMES = set(MONTHS + WEEKDAYS) | {
    "i", "i'm", "i've", "i'd", "i'll", "a", "an", "the", "this", "that", "these", "those",
    "he", "she", "it", "we", "they", "you", "mr", "mrs", "ms", "dr", "prof", "st",
    "rs", "inr", "usd", "km", "kg",
}


@dataclass
class Sentence:
    id: str
    source: str
    pool: str
    refs: dict[str, str] = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    kinds: tuple[str, ...] = ()

    @property
    def n_kinds(self) -> int:
        return len(self.kinds)


@dataclass
class SplitConfig:
    seed: int = 20261228
    dev_size: int = 100
    test_size: int = 200
    min_kinds: int = 2
    control_share: float = 0.15
    min_words: int = 6
    max_words: int = 50
    require_refs: bool = False
    ref_langs: tuple[str, ...] = ("hi", "ta")

    def total(self) -> int:
        return self.dev_size + self.test_size


# ---------------------------------------------------------------- tagging

def normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()


def _has_name(text: str) -> bool:
    """A capitalised word that does not start a sentence and is not a stop word."""
    starts = {0}
    for m in re.finditer(r"[.!?:;\"“(]\s+", text):
        starts.add(m.end())
    for m in WORD_RE.finditer(text):
        w = m.group().strip(".-'’")
        if not w or not w[0].isupper() or m.start() in starts:
            continue
        if w.lower() in NOT_NAMES or w.isupper() and len(w) == 1:
            continue
        return True
    return False


def tag(text: str) -> tuple[str, ...]:
    """The kinds of critical content in an English sentence, in KINDS order."""
    text = normalise(text)
    kinds = set()
    has_number = bool(extract_numbers(text))
    if has_number:
        kinds.add("number")
    for m in DATE_RE.finditer(text):
        word = m.group().rstrip(".").lower()
        if word in AMBIGUOUS_MONTHS and not re.search(r"\d", text[max(0, m.start() - 6):m.end() + 6]):
            continue
        kinds.add("date")
        break
    if _has_name(text):
        kinds.add("name")
    if NEGATION_RE.search(text):
        kinds.add("negation")
    for m in UNIT_RE.finditer(text):
        if UNIT_NEEDS_NUMBER.match(m.group()) and not has_number:
            continue
        kinds.add("unit")
        break
    return tuple(k for k in KINDS if k in kinds)


# ---------------------------------------------------------------- loading

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pool(path: Path, name: str | None = None) -> list[Sentence]:
    """Read a JSON-lines pool file: ``id``, ``source``, optional ``refs``.

    A plain text file (one sentence a line) also works; its ids are
    ``<name>-<line number>``, so keep the file unchanged once a split uses it.
    """
    name = name or path.stem
    out = []
    lines = path.read_text(encoding="utf-8").splitlines()
    as_json = path.suffix == ".jsonl"
    for i, line in enumerate(lines, start=1):
        if not line.strip() or (not as_json and line.lstrip().startswith("#")):
            continue
        if as_json:
            row = json.loads(line)
            sid = str(row["id"])
            src = row["source"]
            refs = dict(row.get("refs") or {})
            extra = {k: v for k, v in row.items() if k not in {"id", "source", "refs"}}
        else:
            sid, src, refs, extra = f"{name}-{i}", line.strip(), {}, {}
        out.append(Sentence(id=sid, source=src, pool=name, refs=refs, extra=extra))
    return out


# ---------------------------------------------------------------- picking

def sort_key(seed: int, *parts: str) -> str:
    return hashlib.sha256(":".join([str(seed), *parts]).encode("utf-8")).hexdigest()


def eligible(sentences: Iterable[Sentence], cfg: SplitConfig) -> tuple[list[Sentence], dict[str, int]]:
    """Apply the length, reference and duplicate filters; count what was dropped."""
    dropped = {"too_short": 0, "too_long": 0, "missing_refs": 0, "duplicate": 0}
    seen: dict[str, Sentence] = {}
    ids: set[str] = set()
    out = []
    # Sort first so that which copy of a duplicate survives does not depend on file order.
    for s in sorted(sentences, key=lambda x: (x.pool, _natural(x.id))):
        if s.id in ids:
            raise ValueError(f"id {s.id!r} appears twice in the pool; ids must be unique")
        ids.add(s.id)
        n = len(normalise(s.source).split())
        if n < cfg.min_words:
            dropped["too_short"] += 1
            continue
        if n > cfg.max_words:
            dropped["too_long"] += 1
            continue
        if cfg.require_refs and not all(s.refs.get(lang) for lang in cfg.ref_langs):
            dropped["missing_refs"] += 1
            continue
        key = normalise(s.source).casefold()
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen[key] = s
        s.kinds = tag(s.source)
        out.append(s)
    return out, dropped


def _natural(sid: str) -> list:
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", sid)]


def _stratum(s: Sentence, kind_counts: dict[str, int]) -> str:
    if not s.kinds:
        return f"{s.pool}|control"
    rarest = min(s.kinds, key=lambda k: (kind_counts.get(k, 0), KINDS.index(k)))
    return f"{s.pool}|{rarest}"


def _round_robin(groups: dict[str, list[Sentence]], n: int) -> list[Sentence]:
    queues = {k: list(v) for k, v in sorted(groups.items())}
    out: list[Sentence] = []
    while len(out) < n and any(queues.values()):
        for k in list(queues):
            if queues[k] and len(out) < n:
                out.append(queues[k].pop(0))
    return out


@dataclass
class Split:
    config: SplitConfig
    dev: list[Sentence]
    test: list[Sentence]
    pool_size: int
    dropped: dict[str, int]
    strata: dict[str, str]  # id -> stratum
    notes: list[str] = field(default_factory=list)


def make_split(sentences: list[Sentence], cfg: SplitConfig) -> Split:
    pool, dropped = eligible(sentences, cfg)
    kind_counts = {k: sum(k in s.kinds for s in pool) for k in KINDS}
    keyed = sorted(pool, key=lambda s: sort_key(cfg.seed, "pick", s.id))

    dense = [s for s in keyed if s.n_kinds >= cfg.min_kinds]
    controls = [s for s in keyed if not s.kinds]
    strata = {s.id: _stratum(s, kind_counts) for s in pool}

    total = cfg.total()
    n_control = min(round(total * cfg.control_share), len(controls))
    n_dense = total - n_control
    notes = []

    def grouped(items: list[Sentence]) -> dict[str, list[Sentence]]:
        g: dict[str, list[Sentence]] = {}
        for s in items:
            g.setdefault(strata[s.id], []).append(s)
        return g

    chosen = _round_robin(grouped(dense), n_dense)
    if len(chosen) < n_dense:
        notes.append(f"only {len(chosen)} sentences have {cfg.min_kinds}+ kinds of critical content; "
                     f"filled the rest with the next densest sentences")
        taken = {s.id for s in chosen}
        rest = [s for s in keyed if s.id not in taken and s.kinds and s.n_kinds < cfg.min_kinds]
        rest.sort(key=lambda s: (-s.n_kinds, sort_key(cfg.seed, "pick", s.id)))
        chosen += _round_robin(grouped(rest), n_dense - len(chosen))
    chosen += _round_robin(grouped(controls), n_control)
    if len(chosen) < total:
        taken = {s.id for s in chosen}
        spare = [s for s in keyed if s.id not in taken]
        chosen += spare[: total - len(chosen)]
    if len(chosen) < total:
        notes.append(f"the pool has only {len(chosen)} eligible sentences for {total} requested")

    # Split each stratum between test and dev in proportion, in a second key order.
    test_frac = cfg.test_size / total if total else 0
    dev, test = [], []
    by_stratum = grouped(chosen)
    for name in sorted(by_stratum):
        items = sorted(by_stratum[name], key=lambda s: sort_key(cfg.seed, "split", s.id))
        n_test_here = 0
        for i, s in enumerate(items):
            if n_test_here < round((i + 1) * test_frac):
                test.append(s)
                n_test_here += 1
            else:
                dev.append(s)
    # Rounding per stratum can leave the totals off by a few; move the overflow.
    _rebalance(dev, test, cfg)
    dev.sort(key=lambda s: sort_key(cfg.seed, "order", s.id))
    test.sort(key=lambda s: sort_key(cfg.seed, "order", s.id))
    return Split(cfg, dev, test, len(pool), dropped, strata, notes)


def _rebalance(dev: list[Sentence], test: list[Sentence], cfg: SplitConfig) -> None:
    total = len(dev) + len(test)
    want_test = round(total * cfg.test_size / cfg.total()) if cfg.total() else 0
    while len(test) > want_test:
        s = max(test, key=lambda x: sort_key(cfg.seed, "move", x.id))
        test.remove(s)
        dev.append(s)
    while len(test) < want_test:
        s = max(dev, key=lambda x: sort_key(cfg.seed, "move", x.id))
        dev.remove(s)
        test.append(s)


# ---------------------------------------------------------------- outputs

def summary(split: Split) -> dict:
    def counts(items: list[Sentence]) -> dict:
        return {
            "sentences": len(items),
            "by_pool": _count(s.pool for s in items),
            "by_kind": {k: sum(k in s.kinds for s in items) for k in KINDS},
            "controls": sum(not s.kinds for s in items),
            "dense": sum(s.n_kinds >= split.config.min_kinds for s in items),
        }
    return {"dev": counts(split.dev), "test": counts(split.test)}


def _count(values: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def build_manifest(split: Split, pool_files: dict[str, Path], name: str, status: str = "draft") -> dict:
    cfg = asdict(split.config)
    cfg["ref_langs"] = list(split.config.ref_langs)
    rows = []
    for part, items in (("dev", split.dev), ("test", split.test)):
        for s in items:
            rows.append({"id": s.id, "pool": s.pool, "split": part, "kinds": list(s.kinds),
                         "stratum": split.strata[s.id], "source_sha256": text_sha256(s.source)})
    return {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        "status": status,
        "config": cfg,
        "pools": {n: {"file": p.name, "sha256": file_sha256(p)} for n, p in sorted(pool_files.items())},
        "pool_eligible": split.pool_size,
        "dropped": split.dropped,
        "summary": summary(split),
        "notes": split.notes,
        "sentences": rows,
    }


def write_split_files(split: Split, out_dir: Path) -> None:
    """Write dev.jsonl and test.jsonl with the full text (keep these out of git)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for part, items in (("dev", split.dev), ("test", split.test)):
        with (out_dir / f"{part}.jsonl").open("w", encoding="utf-8") as fh:
            for s in items:
                row = {"id": s.id, "source": s.source, "refs": s.refs, "pool": s.pool,
                       "kinds": list(s.kinds), **s.extra}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_from_manifest(manifest: dict, sentences: list[Sentence]) -> dict[str, list[Sentence]]:
    """Rebuild dev and test from a manifest; raise if a sentence is missing or changed."""
    by_id = {s.id: s for s in sentences}
    out: dict[str, list[Sentence]] = {"dev": [], "test": []}
    problems = []
    for row in manifest["sentences"]:
        s = by_id.get(row["id"])
        if s is None:
            problems.append(f"{row['id']}: not in the pool files")
            continue
        if text_sha256(s.source) != row["source_sha256"]:
            problems.append(f"{row['id']}: source text differs from the manifest")
            continue
        s.kinds = tuple(row["kinds"])
        out[row["split"]].append(s)
    if problems:
        head = "\n  ".join(problems[:10])
        more = f"\n  ... and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise ValueError(f"{len(problems)} sentence(s) do not match the manifest:\n  {head}{more}")
    return out


def verify_manifest(manifest: dict, sentences: list[Sentence], pool_files: dict[str, Path]) -> list[str]:
    """Check a manifest against the pool files. Returns warnings; raises on a real mismatch.

    Re-running the picker with the manifest's config must give the same ids in
    the same splits, and every chosen sentence must have the same text.
    """
    warnings = []
    for name, info in manifest["pools"].items():
        p = pool_files.get(name)
        if p is None:
            raise ValueError(f"pool {name!r} from the manifest was not given")
        if file_sha256(p) != info["sha256"]:
            warnings.append(f"pool {name!r}: file hash differs from the manifest (checking sentences)")
    split_from_manifest(manifest, sentences)
    cfg_d = dict(manifest["config"])
    cfg_d["ref_langs"] = tuple(cfg_d["ref_langs"])
    cfg = SplitConfig(**cfg_d)
    again = make_split([Sentence(s.id, s.source, s.pool, dict(s.refs), dict(s.extra)) for s in sentences], cfg)
    got = {(s.id, "dev") for s in again.dev} | {(s.id, "test") for s in again.test}
    want = {(r["id"], r["split"]) for r in manifest["sentences"]}
    if got != want:
        if not warnings:
            raise ValueError("re-running the picker gives a different split; the code or settings changed")
        warnings.append("re-running the picker gives a different split, because the pool files changed; "
                        "the manifest's sentences themselves still match")
    return warnings

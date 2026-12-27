"""Run the small MT model on a sentence file: N candidates, chrF++ and timing.

Used by ``scripts/run_small_model.py`` (see docs/running_the_small_model.md).
For each target language it writes:

* ``<out>/<lang>.jsonl``: one line per sentence with the beam output, the N
  sampled candidates and the verifier's flags for each.
* ``<out>/summary.json`` and ``<out>/baseline.md``: chrF++ (when references
  exist) and timing, ready for the baseline table.

The translator is passed in, so tests use a fake one and need no model.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from safe_mt.verifier import Verifier


@dataclass
class Example:
    id: str
    source: str
    refs: dict[str, str] = field(default_factory=dict)


def load_examples(path: str | Path, limit: int | None = None) -> list[Example]:
    """Read a ``.txt`` file (one English sentence per line) or a ``.jsonl``
    file with ``id``, ``source`` and optional ``refs`` (``{"hi": ..., "ta": ...}``)."""
    p = Path(path)
    out: list[Example] = []
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, line in enumerate(lines):
        if p.suffix == ".jsonl":
            d = json.loads(line)
            out.append(Example(str(d.get("id", i)), d["source"], dict(d.get("refs") or {})))
        else:
            if line.lstrip().startswith("#"):
                continue
            out.append(Example(str(i), line.strip()))
        if limit and len(out) >= limit:
            break
    return out


def _batches(items: list[Any], size: int) -> Iterable[list[Any]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _flag_summary(report: Any) -> dict[str, Any]:
    return {
        "critical": report.is_critical,
        "max_severity": report.max_severity.value if report.max_severity else None,
        "flags": [f"{f.severity.value}:{f.category}" for f in report.flags],
    }


def run_language(translator: Any, examples: list[Example], tgt_lang: str, n: int,
                 batch_size: int = 16, verifier: Verifier | None = None,
                 src_lang: str = "en", log: Any = print) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Translate every example into ``tgt_lang``: one beam output and ``n`` samples."""
    verifier = verifier or Verifier.default()
    sources = [e.source for e in examples]
    gen_before = getattr(translator, "generate_seconds", 0.0)

    t0 = time.perf_counter()
    beam: list[str] = []
    for chunk in _batches(sources, batch_size):
        beam.extend(out[0] if out else "" for out in translator.translate_batch(chunk, src_lang, tgt_lang, n=1))
    beam_wall = time.perf_counter() - t0
    beam_gen = getattr(translator, "generate_seconds", 0.0) - gen_before
    log(f"[{tgt_lang}] beam outputs: {len(beam)} sentences in {beam_wall:.1f}s")

    samples: list[list[str]] = []
    t1 = time.perf_counter()
    if n > 1:
        # Fewer sentences per batch when sampling, since each one is repeated n times.
        per_batch = max(1, batch_size // max(1, n // 2))
        for chunk in _batches(sources, per_batch):
            samples.extend(translator.translate_batch(chunk, src_lang, tgt_lang, n=n))
    else:
        samples = [[b] for b in beam]
    sample_wall = time.perf_counter() - t1
    sample_gen = getattr(translator, "generate_seconds", 0.0) - gen_before - beam_gen
    log(f"[{tgt_lang}] {n} samples each: {len(samples)} sentences in {sample_wall:.1f}s")

    rows: list[dict[str, Any]] = []
    for ex, b, cands in zip(examples, beam, samples):
        b_rep = verifier.verify(ex.source, b, src_lang, tgt_lang)
        c_reps = verifier.verify_many(ex.source, cands, src_lang, tgt_lang)
        rows.append({
            "id": ex.id,
            "source": ex.source,
            "reference": ex.refs.get(tgt_lang),
            "beam": b,
            "beam_check": _flag_summary(b_rep),
            "candidates": [{"text": c, **_flag_summary(r)} for c, r in zip(cands, c_reps)],
        })

    summary = summarise(rows, tgt_lang, n)
    summary["timing"] = {
        "beam_wall_seconds": round(beam_wall, 2),
        "beam_generate_seconds": round(beam_gen, 2),
        "sample_wall_seconds": round(sample_wall, 2),
        "sample_generate_seconds": round(sample_gen, 2),
        "beam_seconds_per_sentence": round(beam_wall / max(1, len(rows)), 3),
        "sample_seconds_per_sentence": round(sample_wall / max(1, len(rows)), 3),
    }
    return rows, summary


def summarise(rows: list[dict[str, Any]], tgt_lang: str, n: int) -> dict[str, Any]:
    """chrF++ (if every row has a reference) and verifier flag rates."""
    s: dict[str, Any] = {"tgt_lang": tgt_lang, "sentences": len(rows), "n": n}
    if rows:
        s["mean_unique_candidates"] = round(statistics.mean(len(r["candidates"]) for r in rows), 2)
        s["beam_critical_rate"] = round(sum(r["beam_check"]["critical"] for r in rows) / len(rows), 3)
        cands = [c for r in rows for c in r["candidates"]]
        s["candidate_critical_rate"] = round(sum(c["critical"] for c in cands) / max(1, len(cands)), 3)
        s["sentences_with_a_clean_candidate"] = round(
            sum(any(not c["critical"] for c in r["candidates"]) for r in rows) / len(rows), 3)
    refs = [r["reference"] for r in rows]
    if rows and all(refs):
        from safe_mt.eval.chrf import corpus_chrfpp, sentence_chrfpp, signature

        s["chrfpp_beam"] = corpus_chrfpp([r["beam"] for r in rows], refs)  # the baseline number
        first = [r["candidates"][0]["text"] if r["candidates"] else "" for r in rows]
        s["chrfpp_first_sample"] = corpus_chrfpp(first, refs)
        best = []
        for r in rows:
            scored = [(sentence_chrfpp(c["text"], r["reference"]), c["text"]) for c in r["candidates"]] or [(0.0, "")]
            best.append(max(scored)[1])
        s["chrfpp_oracle_best_of_n"] = corpus_chrfpp(best, refs)  # upper bound, uses the reference
        s["chrf_signature"] = signature()
    else:
        s["chrfpp_beam"] = None
        s["note"] = "no references for every sentence, so no chrF++"
    return s


def baseline_markdown(meta: dict[str, Any], summaries: list[dict[str, Any]]) -> str:
    """The baseline table for the first review (chrF++ and GPU seconds)."""
    dev = meta.get("device", {})
    hw = dev.get("gpu") or dev.get("device", "?")
    lines = [
        f"# Small-model baseline: {meta.get('model')}",
        "",
        f"- Data: `{meta.get('input')}` ({meta.get('sentences')} sentences)",
        f"- Hardware: {hw}; model load {meta.get('load_seconds')} s; run on {meta.get('date')}",
        f"- N = {meta.get('n')} sampled candidates (temperature {meta.get('temperature')}); "
        f"baseline output = beam search ({meta.get('num_beams')} beams)",
        "",
        "| Target | chrF++ (beam) | chrF++ (one sample) | chrF++ (oracle best of N) | Beam s/sent | N-sample s/sent | Critical flags, beam | Critical flags, candidates |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        t = s.get("timing", {})
        lines.append(
            f"| en→{s['tgt_lang']} | {s.get('chrfpp_beam', '-') or '-'} | {s.get('chrfpp_first_sample', '-')} "
            f"| {s.get('chrfpp_oracle_best_of_n', '-')} | {t.get('beam_seconds_per_sentence', '-')} "
            f"| {t.get('sample_seconds_per_sentence', '-')} | {s.get('beam_critical_rate', '-')} "
            f"| {s.get('candidate_critical_rate', '-')} |"
        )
    sig = next((s.get("chrf_signature") for s in summaries if s.get("chrf_signature")), None)
    if sig:
        lines += ["", f"chrF++ signature: `{sig}`"]
    lines += [
        "",
        "The oracle column picks each sentence's best candidate using the reference, so it is an upper bound, "
        "not a method. Critical flags come from the Sprint 1 verifier (numbers, script, source copy) and are not "
        "yet checked by a native speaker.",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: str | Path, meta: dict[str, Any], per_lang: dict[str, tuple[list[dict], dict]]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for lang, (rows, _) in per_lang.items():
        with (out / f"{lang}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summaries = [s for _, s in per_lang.values()]
    (out / "summary.json").write_text(
        json.dumps({"meta": meta, "languages": summaries}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "baseline.md").write_text(baseline_markdown(meta, summaries), encoding="utf-8")
    return out

"""Run the small MT model: N Hindi and Tamil candidates, chrF++ and timing.

    # Monday demo: the 12 sample sentences, no references needed
    python scripts/run_small_model.py --input data/samples/demo_en.txt -n 4

    # Baseline: 200 FLORES+ dev sentences with references (see fetch_eval_data.py)
    python scripts/run_small_model.py --input data/private/flores_dev.jsonl --limit 200 -n 8

Outputs go to ``runs/<date>-<backend>/`` (git-ignored): ``hi.jsonl``,
``ta.jsonl``, ``summary.json`` and ``baseline.md``. See
docs/running_the_small_model.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from safe_mt.config import load_config  # noqa: E402
from safe_mt.eval.small_model import load_examples, run_language, write_outputs  # noqa: E402
from safe_mt.verifier import Verifier  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "data" / "samples" / "demo_en.txt"))
    ap.add_argument("--tgt", nargs="+", default=["hi", "ta"], choices=["hi", "ta"])
    ap.add_argument("-n", type=int, default=None, help="candidates per sentence (default: config num_candidates)")
    ap.add_argument("--limit", type=int, default=None, help="only the first K sentences")
    ap.add_argument("--backend", choices=["nllb", "indictrans2"], default=None)
    ap.add_argument("--model", default=None, help="override the Hugging Face model id")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--fp32", action="store_true", help="full precision on the GPU (default there is fp16)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from safe_mt.pipeline.translate import device_info, make_translator

    cfg = load_config(args.config)
    tcfg = cfg.get("translation", {})
    n = args.n or tcfg.get("num_candidates", 8)
    examples = load_examples(args.input, args.limit)
    print(f"{len(examples)} sentences from {args.input}; loading the model ...")

    translator = make_translator(cfg, backend=args.backend, model=args.model, device=args.device,
                                 half=False if args.fp32 else None)
    print(f"loaded {translator.model_name} on {translator.device} in {translator.load_seconds:.1f}s")

    verifier = Verifier.default(cfg)
    per_lang = {}
    for lang in args.tgt:
        per_lang[lang] = run_language(translator, examples, lang, n, batch_size=args.batch_size, verifier=verifier)

    now = datetime.now(timezone.utc)
    meta = {
        "model": translator.model_name,
        "backend": translator.backend,
        "input": args.input,
        "sentences": len(examples),
        "n": n,
        "temperature": translator.temperature,
        "num_beams": translator.num_beams,
        "fp16": translator.half,
        "seed": translator.seed,
        "batch_size": args.batch_size,
        "load_seconds": round(translator.load_seconds, 2),
        "total_generate_seconds": round(translator.generate_seconds, 2),
        "device": device_info(translator.device),
        "date": now.strftime("%Y-%m-%d %H:%M UTC"),
    }
    out = args.out or ROOT / "runs" / f"{now:%Y%m%d-%H%M}-{translator.backend}"
    path = write_outputs(out, meta, per_lang)
    print((path / "baseline.md").read_text(encoding="utf-8"))
    print(f"outputs in {path}")
    for lang, (rows, _) in per_lang.items():
        print(f"\nFirst sentences, en->{lang}:")
        for r in rows[:3]:
            print(f"  EN  {r['source']}")
            print(f"  BEAM {r['beam']}  {' '.join(r['beam_check']['flags'])}")
            for c in r["candidates"][:n]:
                print(f"   -  {c['text']}  {' '.join(c['flags'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

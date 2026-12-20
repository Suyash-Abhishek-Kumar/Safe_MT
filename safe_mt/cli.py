"""Command-line entry point.

    python -m safe_mt verify --source "..." --candidate "..." --src-lang en --tgt-lang hi
    python -m safe_mt translate --source "..." --src-lang en --tgt-lang hi -n 4   # needs model weights
"""

from __future__ import annotations

import argparse
import json
import sys

from safe_mt.config import load_config
from safe_mt.verifier import Verifier


def _cmd_verify(args: argparse.Namespace) -> int:
    verifier = Verifier.default(load_config(args.config))
    report = verifier.verify(args.source, args.candidate, args.src_lang, args.tgt_lang)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 1 if report.is_critical else 0


def _cmd_translate(args: argparse.Namespace) -> int:
    from safe_mt.pipeline.pipeline import SafeMTPipeline
    from safe_mt.pipeline.router import Router
    from safe_mt.pipeline.translate import make_translator

    cfg = load_config(args.config)
    rcfg = cfg.get("router", {})
    translator = make_translator(cfg, backend=args.backend, device=args.device)
    verifier = Verifier.default(cfg)
    router = Router(rcfg.get("qe_threshold", 0.75), rcfg.get("use_verifier", True))
    pipe = SafeMTPipeline(translator, verifier=verifier, router=router)
    result = pipe.run(args.source, args.src_lang, args.tgt_lang, n=args.n)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="safe-mt", description="Safe MT command-line tools")
    parser.add_argument("--config", default=None, help="TOML config (default: configs/default.toml)")
    sub = parser.add_subparsers(dest="command", required=True)

    v = sub.add_parser("verify", help="check one candidate translation against its source")
    v.add_argument("--source", required=True)
    v.add_argument("--candidate", required=True)
    v.add_argument("--src-lang", default="en", choices=["en", "hi", "ta"])
    v.add_argument("--tgt-lang", required=True, choices=["en", "hi", "ta"])
    v.set_defaults(func=_cmd_verify)

    t = sub.add_parser("translate", help="translate into N candidates and check each (needs model weights)")
    t.add_argument("--source", required=True)
    t.add_argument("--src-lang", default="en", choices=["en", "hi", "ta"])
    t.add_argument("--tgt-lang", required=True, choices=["en", "hi", "ta"])
    t.add_argument("-n", type=int, default=4)
    t.add_argument("--backend", choices=["nllb", "indictrans2"], default=None,
                   help="translation model (default: [translation] backend in the config)")
    t.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    t.set_defaults(func=_cmd_translate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

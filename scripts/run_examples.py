"""Run the Sprint 1 verifier on data/examples/examples.jsonl and print a summary.

    python scripts/run_examples.py            # summary table
    python scripts/run_examples.py --json     # full reports
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from safe_mt.config import load_config  # noqa: E402
from safe_mt.verifier import Verifier  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "data" / "examples" / "examples.jsonl"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    verifier = Verifier.default(load_config())
    ok = True
    for line in Path(args.file).read_text(encoding="utf-8").splitlines():
        ex = json.loads(line)
        report = verifier.verify(ex["source"], ex["candidate"], ex["src_lang"], ex["tgt_lang"])
        got = sorted({f.category for f in report.flags})
        match = got == sorted(ex.get("expected_flags", got))
        ok &= match
        if args.json:
            print(json.dumps({"id": ex["id"], **report.to_dict()}, ensure_ascii=False))
            continue
        status = "ok " if match else "DIFF"
        print(f"[{status}] {ex['id']:<22} {', '.join(got) or '-'}")
        for f in report.flags:
            print(f"         {f.severity.value:<8} {f.message}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

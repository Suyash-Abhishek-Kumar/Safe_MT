"""Pick Safe MT's source sentences and split them into dev and test.

    # 1. Download the pools (gated on Hugging Face: log in and accept the terms first)
    python scripts/fetch_eval_data.py flores --split dev
    python scripts/fetch_eval_data.py flores --split devtest
    python scripts/fetch_eval_data.py in22

    # 2. Pick and split (sizes and seed are the defaults; change them before freezing)
    python scripts/make_split.py make \\
        --pool data/private/flores_dev.jsonl --pool data/private/flores_devtest.jsonl \\
        --pool data/private/in22_gen.jsonl --require-refs

    # 3. Anyone can check the split later from the same pool files
    python scripts/make_split.py verify data/splits/safe_mt_v1.manifest.json \\
        --pool data/private/flores_dev.jsonl --pool data/private/flores_devtest.jsonl \\
        --pool data/private/in22_gen.jsonl

``make`` writes the manifest to ``data/splits/<name>.manifest.json`` (ids,
hashes and settings, no sentence text, safe to commit) and the sentences to
``data/private/splits/<name>/dev.jsonl`` and ``test.jsonl`` (git-ignored;
FLORES+ must not be redistributed). A pool is a JSON-lines file with ``id``,
``source`` and optional ``refs``, or a plain text file with one sentence a
line (for fresh public text). Give ``name=path`` to name a pool; otherwise the
file name is used.

A manifest whose status is ``frozen`` is never overwritten. Freezing is a
decision for the team and the guide: pass ``--status frozen`` only then.
See docs/dev_test_split.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from safe_mt.data.split import (KINDS, SplitConfig, build_manifest, load_pool, make_split,  # noqa: E402
                                split_from_manifest, verify_manifest, write_split_files)


def parse_pools(values: list[str]) -> dict[str, Path]:
    pools: dict[str, Path] = {}
    for v in values:
        name, _, path = v.partition("=") if "=" in v else ("", "", v)
        p = Path(path)
        name = name or p.stem
        if name in pools:
            raise SystemExit(f"two pools are both called {name!r}; name them with name=path")
        if not p.exists():
            raise SystemExit(f"pool file not found: {p}")
        pools[name] = p
    return pools


def load_all(pools: dict[str, Path]):
    sentences = []
    for name, p in pools.items():
        sentences += load_pool(p, name)
    return sentences


def print_summary(manifest: dict) -> None:
    print(f"eligible sentences in the pool: {manifest['pool_eligible']}  dropped: {manifest['dropped']}")
    for part in ("dev", "test"):
        s = manifest["summary"][part]
        kinds = ", ".join(f"{k} {s['by_kind'][k]}" for k in KINDS)
        print(f"{part:>4}: {s['sentences']} sentences ({s['dense']} dense, {s['controls']} controls); "
              f"{kinds}; pools {s['by_pool']}")
    for note in manifest["notes"]:
        print(f"note: {note}")


def cmd_make(args) -> int:
    pools = parse_pools(args.pool)
    out_manifest = Path(args.manifest_dir) / f"{args.name}.manifest.json"
    if out_manifest.exists():
        old = json.loads(out_manifest.read_text(encoding="utf-8"))
        if old.get("status") == "frozen":
            print(f"{out_manifest} is frozen; not overwriting it. Use a new --name.", file=sys.stderr)
            return 2
        if not args.overwrite:
            print(f"{out_manifest} exists; pass --overwrite to replace this draft.", file=sys.stderr)
            return 2
    cfg = SplitConfig(seed=args.seed, dev_size=args.dev, test_size=args.test, min_kinds=args.min_kinds,
                      control_share=args.control_share, min_words=args.min_words, max_words=args.max_words,
                      require_refs=args.require_refs)
    split = make_split(load_all(pools), cfg)
    manifest = build_manifest(split, pools, args.name, status=args.status)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    text_dir = Path(args.text_dir) / args.name
    write_split_files(split, text_dir)
    print_summary(manifest)
    print(f"wrote {out_manifest} (commit this) and {text_dir}/dev.jsonl, test.jsonl (do not commit)")
    return 0


def cmd_verify(args) -> int:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pools = parse_pools(args.pool)
    sentences = load_all(pools)
    try:
        warnings = verify_manifest(manifest, sentences, pools)
    except ValueError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    for w in warnings:
        print(f"warning: {w}")
    if args.write:
        from safe_mt.data.split import Split
        parts = split_from_manifest(manifest, sentences)
        text_dir = Path(args.text_dir) / manifest["name"]
        write_split_files(Split(SplitConfig(), parts["dev"], parts["test"], 0, {}, {}), text_dir)
        print(f"wrote {text_dir}/dev.jsonl and test.jsonl")
    n = len(manifest["sentences"])
    print(f"OK: all {n} sentences of {manifest['name']} ({manifest['status']}) match the pool files")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("make", help="pick sentences and write a new split")
    m.add_argument("--pool", action="append", required=True, help="pool file, or name=path (repeat)")
    m.add_argument("--name", default="safe_mt_v1")
    m.add_argument("--seed", type=int, default=SplitConfig.seed)
    m.add_argument("--dev", type=int, default=SplitConfig.dev_size, help="dev sentences")
    m.add_argument("--test", type=int, default=SplitConfig.test_size, help="test sentences")
    m.add_argument("--min-kinds", type=int, default=SplitConfig.min_kinds,
                   help="kinds of critical content a sentence needs to count as dense")
    m.add_argument("--control-share", type=float, default=SplitConfig.control_share,
                   help="share of sentences with no critical content (for false-alarm rates)")
    m.add_argument("--min-words", type=int, default=SplitConfig.min_words)
    m.add_argument("--max-words", type=int, default=SplitConfig.max_words)
    m.add_argument("--require-refs", action="store_true", help="only sentences with Hindi and Tamil references")
    m.add_argument("--status", choices=["draft", "frozen"], default="draft")
    m.add_argument("--overwrite", action="store_true", help="replace an existing draft manifest")
    m.add_argument("--manifest-dir", default=str(ROOT / "data" / "splits"))
    m.add_argument("--text-dir", default=str(ROOT / "data" / "private" / "splits"))
    m.set_defaults(func=cmd_make)

    v = sub.add_parser("verify", help="check a manifest against the pool files")
    v.add_argument("manifest")
    v.add_argument("--pool", action="append", required=True)
    v.add_argument("--write", action="store_true", help="also rewrite dev.jsonl and test.jsonl from the manifest")
    v.add_argument("--text-dir", default=str(ROOT / "data" / "private" / "splits"))
    v.set_defaults(func=cmd_verify)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

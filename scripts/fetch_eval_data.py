"""Download an English-Hindi-Tamil evaluation set with references, for chrF++.

    huggingface-cli login                      # once; both sets are gated
    python scripts/fetch_eval_data.py flores --split dev
    python scripts/fetch_eval_data.py in22

Writes ``data/private/<name>.jsonl`` with ``id``, ``source`` (English) and
``refs`` ({"hi": ..., "ta": ...}). ``data/private/`` is git-ignored: FLORES+
asks that its files are not redistributed publicly, and this repo is public.

* FLORES+ (openlanguagedata/flores_plus): CC BY-SA 4.0, dev 997 and devtest
  1012 sentences. Accept its conditions on Hugging Face first. Its card says
  it must not be used as training data.
* IN22-Gen (ai4bharat/IN22-Gen): CC BY 4.0, 1024 sentences across 13 domains.
  Accept its conditions on Hugging Face first. Note that IndicTrans2 comes from
  the same group, so IN22 suits comparisons but say so when reporting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = {"en": "eng_Latn", "hi": "hin_Deva", "ta": "tam_Taml"}


def fetch_flores(split: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    texts: dict[str, dict[str, str]] = {}
    for short, code in LANGS.items():
        path = hf_hub_download("openlanguagedata/flores_plus", f"{split}/{code}.jsonl", repo_type="dataset")
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            texts.setdefault(str(row["id"]), {})[short] = row["text"]
    rows = []
    for sid in sorted(texts, key=lambda x: int(x) if x.isdigit() else x):
        t = texts[sid]
        if all(k in t for k in LANGS):
            rows.append({"id": f"flores-{split}-{sid}", "source": t["en"], "refs": {"hi": t["hi"], "ta": t["ta"]}})
    return rows


def fetch_in22() -> list[dict]:
    from datasets import load_dataset

    by_id: dict[str, dict] = {}
    for short in ("hi", "ta"):
        code = LANGS[short]
        ds = load_dataset("ai4bharat/IN22-Gen", f"eng_Latn-{code}", split="gen")
        for row in ds:
            sid = str(row["id"])
            d = by_id.setdefault(sid, {"id": f"in22gen-{sid}", "source": row["sentence_eng_Latn"],
                                       "domain": row.get("domain"), "refs": {}})
            d["refs"][short] = row[f"sentence_{code}"]
    return [d for d in by_id.values() if len(d["refs"]) == 2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["flores", "in22"])
    ap.add_argument("--split", default="dev", choices=["dev", "devtest"], help="FLORES+ split (tune on dev only)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = fetch_flores(args.split) if args.dataset == "flores" else fetch_in22()
    name = f"flores_{args.split}" if args.dataset == "flores" else "in22_gen"
    out = Path(args.out) if args.out else ROOT / "data" / "private" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} sentences to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

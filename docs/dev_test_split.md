# The dev and test split

Proposal sections 9 and 10.1: source sentences are chosen for dense critical
content, verifier rules, thresholds and router settings are tuned on **dev
only**, and the **test** split is run once, after the pre-registration is
dated. `scripts/make_split.py` picks the sentences and makes the split so that
anyone can rebuild it and check that it did not change.

**Status: draft.** Nothing here is frozen. Freezing the split (sizes, pools,
seed) is a decision for the team and the guide.

## Run it

The pools are gated on Hugging Face, so run this in Colab (section 4 of
`notebooks/run_small_model_colab.ipynb`) or anywhere you are logged in and have
accepted the FLORES+ and IN22-Gen conditions.

```bash
python scripts/fetch_eval_data.py flores --split dev
python scripts/fetch_eval_data.py flores --split devtest
python scripts/fetch_eval_data.py in22

python scripts/make_split.py make \
    --pool data/private/flores_dev.jsonl \
    --pool data/private/flores_devtest.jsonl \
    --pool data/private/in22_gen.jsonl \
    --require-refs
```

Add fresh public text (proposal: to limit contamination) as a plain text file,
one English sentence per line, with `--pool fresh=data/private/fresh.txt`.
Its ids are `fresh-<line number>`, so keep that file unchanged once a split
uses it. Fresh sentences have no references, so leave out `--require-refs`
when you add them (chrF++ is then reported on the sentences that have them).

Outputs:

| File | What | Commit? |
|---|---|---|
| `data/splits/safe_mt_v1.manifest.json` | seed, settings, sha256 of each pool file, and per sentence: id, pool, split, kinds, sha256 of the source | Yes. It holds no sentence text. |
| `data/private/splits/safe_mt_v1/dev.jsonl`, `test.jsonl` | the sentences with references | No (git-ignored; FLORES+ must not be redistributed) |

`dev.jsonl` and `test.jsonl` work as `--input` for `scripts/run_small_model.py`.

To check a split later, or to rebuild the text files on another machine:

```bash
python scripts/make_split.py verify data/splits/safe_mt_v1.manifest.json \
    --pool data/private/flores_dev.jsonl --pool data/private/flores_devtest.jsonl \
    --pool data/private/in22_gen.jsonl --write
```

It fails if any chosen sentence is missing or its text changed, and if
re-running the picker with the same settings gives a different split.

## How sentences are picked

1. **Filter:** 6 to 50 words; exact duplicates dropped (case and spaces
   ignored); with `--require-refs`, only sentences with a Hindi and a Tamil
   reference.
2. **Tag** each English source with the kinds of critical content it holds:
   `number` (the verifier's own extractor, so "2.5 million" and "five"
   count), `date` (months, weekdays, years, times), `name` (a capitalised
   word that does not start the sentence), `negation` (not, no, never,
   without, n't ...) and `unit` (currency, percent, lengths, weights, and time
   words next to a number). These are selection heuristics, not verifier
   checks.
3. **Dense** sentences have at least 2 kinds (`--min-kinds`). **Controls**
   have none; they are 15% of the set (`--control-share`) so the verifier's
   false alarms can be measured.
4. Every sentence gets a key, sha256(seed, id). Dense sentences are taken
   round-robin across strata (pool x the rarest kind the sentence has), in
   key order, so no pool or kind swamps the set; controls the same way.
5. Each stratum is split between test and dev in proportion to the sizes, so
   both splits have the same mix of pools, kinds and controls.

The result depends only on the seed, the settings and the pool's contents,
not on file order. Adding or removing a pool sentence can change the picks,
which is why the manifest, not the seed, is the frozen record.

## Defaults to confirm before freezing

| Setting | Default | Why |
|---|---|---|
| Test size | 200 | Proposal 9.2: about 200 source sentences per language, labelled by native speakers |
| Dev size | 100 | For tuning; change with `--dev` |
| Pools | FLORES+ dev, FLORES+ devtest, IN22-Gen | No COILD or fresh text yet |
| Dense threshold | 2 kinds | Proposal: oversample sentences likely to hold errors |
| Controls | 15% | For false-alarm rates |
| Seed | 20261228 | The planned freeze date |

The same English sentences are used for Hindi and for Tamil, so "200 per
language" means 200 English sources translated into both.

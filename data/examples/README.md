# Hand-made examples

`examples.jsonl` holds short English to Hindi and English to Tamil pairs, some
correct and some with a planted error, with the flags the Sprint 1 verifier
should raise. They are for demos and regression tests only. They are **not**
evaluation data: the Hindi and Tamil sentences were written for this repo and
still need a native speaker's check (see `docs/linguistic_assumptions.md`).

Run them with:

```bash
python scripts/run_examples.py
```

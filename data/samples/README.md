# Sample inputs

`demo_en.txt` holds twelve English sentences for the Monday demo and for
smoke tests of `scripts/run_small_model.py`. They were written for this repo
to exercise numbers, negation and names. They have no references, so a run on
them gives candidates, verifier flags and timing but no chrF++. They are not
evaluation data.

For chrF++ use an evaluation set with references, downloaded with
`scripts/fetch_eval_data.py` into `data/private/` (git-ignored).

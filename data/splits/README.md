# Dev/test split manifests

Each `<name>.manifest.json` here records one split made by
`scripts/make_split.py`: the seed and settings, a sha256 of each pool file, and
for every chosen sentence its id, pool, split (dev or test), kinds of critical
content and a sha256 of its source text. Manifests hold no sentence text, so
they can be committed even though FLORES+ must not be redistributed.

No split is here yet. A manifest with `"status": "draft"` can still change; one
with `"status": "frozen"` is the split the test results are reported on, and
the script never overwrites it. See `docs/dev_test_split.md`.

# Safe MT

Finding, routing around and optimising against critical translation errors in Hindi and Tamil.

A translation can score well on a quality metric and still change a number, drop a "not" or swap a name. Safe MT builds an inspectable checker for such **critical errors** that understands Hindi and Tamil details (digits in several scripts, numbers written as words, lakh and crore, inflected names, negation), and uses it for three things:

1. **Detection:** do quality scores catch these errors on real translations? (S1, S2)
2. **Routing:** can we send only risky sentences to a large model? (S3)
3. **Selection:** does picking the best of N candidates by QE make output less safe, and does a verifier gate help? (S4)

Final-year B.Tech CSE (AI/ML) major project, two-person team. See the research proposal (draft v1, 11 Dec 2026) for claims, hypotheses and experiments E1 to E6.

## Pipeline

```
STAGE 1  translate                         STAGE 2  check and route
source ─► small MT model ─► N candidates ─► QE score ─► S1 verifier ─► router ─► accept / switch / defer
                                                                         │
                                                         defer ─► large LLM ─► verify again ─► output or human
```

| Part | Code | Status |
|---|---|---|
| Small MT model (N candidates) | `safe_mt/pipeline/translate.py` | NLLB-200 (default) and IndicTrans2 backends, batched, timed; not run with real weights in CI |
| chrF++ baseline and timing | `safe_mt/eval/`, `scripts/run_small_model.py` | Tested with a fake model; see [`docs/running_the_small_model.md`](docs/running_the_small_model.md) |
| QE scoring | `safe_mt/pipeline/qe.py` | COMET-Kiwi adapter written, not run in CI |
| S1 critical-content verifier | `safe_mt/verifier/` | Numbers and script/source-copy checks done and tested; units, dates, names, negation, omission to come |
| S3 router | `safe_mt/pipeline/router.py` | QE-only baseline and critical-aware routing, tested |
| S4 selection | `safe_mt/pipeline/router.py` (`select`) | `qe_only`, `qe_gate`, `random`, tested |
| Deferral to a large model | `safe_mt/pipeline/defer.py` | Placeholder until the Week 1 speed test |
| Whole pipeline | `safe_mt/pipeline/pipeline.py` | Wired end to end with test doubles |
| Dev/test split (draft) | `safe_mt/data/split.py`, `scripts/make_split.py` | Seeded picker with a committed manifest of ids and hashes; not yet run on the real pools, see [`docs/dev_test_split.md`](docs/dev_test_split.md) |

## Repository layout

```
safe_mt/
  types.py            Span, Flag, Severity, VerifierReport
  config.py           loads configs/*.toml
  cli.py              `python -m safe_mt ...`
  verifier/           S1: one module per check, combined by Verifier
  pipeline/           translate, qe, router (+ select), defer, pipeline
  eval/               chrF++ and the small-model runner
  data/               sentence picking and the dev/test split
configs/default.toml  thresholds and severities (placeholders until tuned on dev)
tests/                unit tests (no models needed)
data/examples/        small hand-made examples for demos
data/splits/          dev/test split manifests (ids and hashes only, no text)
docs/                 notes for the team, e.g. linguistic assumptions to confirm
scripts/              run_small_model.py, fetch_eval_data.py, make_split.py, demos
notebooks/            Colab notebook for the Google GPU
```

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # core + tests, no models
pip install -e .                         # optional: installs the `safe-mt` command
python -m pytest -q
```

Running real models (Google GPU or the 24 GB Mac):

```bash
pip install -r requirements-models.txt
python -m safe_mt translate --source "The loan of Rs 2.5 lakh is due on 5 March." --tgt-lang hi -n 4
```

Model weights are downloaded by Hugging Face into its cache and are never committed. CI installs only `requirements.txt`; tests that need models must be marked `@pytest.mark.models`, which is skipped by default.

Check every model and dataset licence before use: NLLB-200 is CC-BY-NC 4.0 (research use), IndicTrans2 is MIT but gated, FLORES+ must not be redistributed, and some COMET models are gated or non-commercial.

## Checking a translation

```bash
python -m safe_mt verify --src-lang en --tgt-lang hi \
  --source "The fee is 2,500 rupees." \
  --candidate "फीस 25,000 रुपये है।"
```

This prints a JSON report: each flag has a check, a category, a severity (critical, major, minor), a message, and the source and target spans involved. The command exits with status 1 when anything critical is found.

## What the verifier checks so far (Sprint 1)

**Numbers** (`safe_mt/verifier/numbers.py`, `lexicons.py`)

- Digits in Western (2500), Devanagari (२५००) and Tamil (௨௫௦௦) form.
- Western (2,500,000) and Indian (25,00,000) digit grouping; decimals (2.5).
- Number words in English, Hindi and Tamil, including compounds (तीन सौ बीस, இருபத்தைந்து, two hundred and fifty).
- Scales: thousand, lakh, crore, million, billion, and Hindi/Tamil forms (हज़ार, लाख, करोड़, ஆயிரம், லட்சம், கோடி, with common Tamil case endings).
- Hindi fractions (डेढ़, ढाई, सवा, साढ़े, पौने) and Tamil half-forms (இரண்டரை).
- Values are compared exactly, so "2.5 crore", "25 million", "ढाई करोड़" and "இரண்டரை கோடி" are equal.
- Flags: `number_mismatch` (critical), `number_omitted` and `number_added` (major), with source and target spans. Errors off by a power of ten get a note pointing at lakh/crore/grouping mix-ups.
- Words that are also common non-number words (एक "a", दो "give", ஆறு "river", ...) are "weak": they can match a number but never raise a flag alone.

**Script and source copy** (`safe_mt/verifier/script.py`)

- `wrong_script` (critical): under 50% of the letters are in the target script.
- `foreign_script_span` (major): another Indic script inside the output.
- `latin_span` (minor): over 30% Latin letters in Hindi or Tamil output.
- `source_copy` (critical): at least half of the candidate's words are copied from the source.
- `empty_output` (critical).
- A hook for a language-ID model (Hindi vs Marathi or Nepali share a script).

Severities and thresholds are placeholders in `configs/default.toml` until the rubric is written and the dev split is tuned. **Linguistic assumptions to confirm with native speakers are listed in [`docs/linguistic_assumptions.md`](docs/linguistic_assumptions.md).**

Run the hand-made examples (no models needed):

```bash
python scripts/run_examples.py
```

## Sprint 1 demo

**Full instructions, model licences and the chrF++ baseline: [`docs/running_the_small_model.md`](docs/running_the_small_model.md).** On Colab, open `notebooks/run_small_model_colab.ipynb`.

Translate the 12 demo sentences into N Hindi and Tamil candidates, with verifier flags and timing:

```bash
python scripts/run_small_model.py --input data/samples/demo_en.txt -n 4
```

Or translate one sentence into N candidates with NLLB-200 and check each:

```bash
pip install -r requirements-models.txt
python -m safe_mt translate --tgt-lang hi -n 4 --source "Take two tablets three times a day for 5 days."
python -m safe_mt translate --tgt-lang ta -n 4 --source "The loan of Rs 2.5 lakh is due on 15 March."
```

The output lists each candidate with its verifier flags and the router's decision. QE is a constant until COMET-Kiwi is switched on in the config, so the router decides on the verifier alone.

## Rules that protect the results

From proposal section 10.1: verifier rules, thresholds and router settings are tuned on the **dev split only**; the test split is run once; hypotheses and thresholds are pre-registered and dated; native-speaker labels are the ground truth.

## Team split (proposal section 14)

- **Person A, verifier and data:** `safe_mt/verifier/`, error injection, rubric and annotation, E1 to E3.
- **Person B, systems, routing and selection:** `safe_mt/pipeline/`, QE, cascade, best-of-N, optional RL, E4 to E6.

## Roadmap

- **Sprint 1 (to 8 Jan):** project setup (done); verifier numbers check and script/language gate (done, needs native-speaker review); run the NLLB demo on the Google GPU and the Mac.
- **Next:** units and currency, dates, named entities with Tamil case endings, negation, omission via alignment, a language-ID model for Hindi vs Marathi or Nepali, error injection, E1 to E5.

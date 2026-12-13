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
| Small MT model (N candidates) | `safe_mt/pipeline/translate.py` | NLLB-200 adapter written, not run in CI; IndicTrans2 placeholder |
| QE scoring | `safe_mt/pipeline/qe.py` | COMET-Kiwi adapter written, not run in CI |
| S1 critical-content verifier | `safe_mt/verifier/` | Interface in place; numbers and script checks in progress |
| S3 router | `safe_mt/pipeline/router.py` | QE-only baseline and critical-aware routing, tested |
| S4 selection | `safe_mt/pipeline/router.py` (`select`) | `qe_only`, `qe_gate`, `random`, tested |
| Deferral to a large model | `safe_mt/pipeline/defer.py` | Placeholder until the Week 1 speed test |
| Whole pipeline | `safe_mt/pipeline/pipeline.py` | Wired end to end with test doubles |

## Repository layout

```
safe_mt/
  types.py            Span, Flag, Severity, VerifierReport
  config.py           loads configs/*.toml
  cli.py              `python -m safe_mt ...`
  verifier/           S1: one module per check, combined by Verifier
  pipeline/           translate, qe, router (+ select), defer, pipeline
configs/default.toml  thresholds and severities (placeholders until tuned on dev)
tests/                unit tests (no models needed)
data/examples/        small hand-made examples for demos
docs/                 notes for the team, e.g. linguistic assumptions to confirm
scripts/              one-off scripts and demos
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

Check every model and dataset licence before use: NLLB-200 is CC-BY-NC 4.0, and some COMET models are gated or non-commercial.

## Checking a translation

```bash
python -m safe_mt verify --src-lang en --tgt-lang hi \
  --source "The fee is 2,500 rupees." \
  --candidate "फीस 25,000 रुपये है।"
```

This prints a JSON report: each flag has a check, a category, a severity (critical, major, minor), a message, and the source and target spans involved. The command exits with status 1 when anything critical is found.

## Rules that protect the results

From proposal section 10.1: verifier rules, thresholds and router settings are tuned on the **dev split only**; the test split is run once; hypotheses and thresholds are pre-registered and dated; native-speaker labels are the ground truth.

## Team split (proposal section 14)

- **Person A, verifier and data:** `safe_mt/verifier/`, error injection, rubric and annotation, E1 to E3.
- **Person B, systems, routing and selection:** `safe_mt/pipeline/`, QE, cascade, best-of-N, optional RL, E4 to E6.

## Roadmap

- **Sprint 1 (to 8 Jan):** project setup; verifier numbers check (all digit systems, number words, lakh and crore) and script/language gate; demo that translates a sentence into N candidates and flags number and script errors.
- **Next:** units and currency, dates, named entities with Tamil case endings, negation, omission via alignment, a language-ID model for Hindi vs Marathi or Nepali, error injection, E1 to E5.

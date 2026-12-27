# Running the small translation model

Stage 1 of the pipeline: a small open model drafts N Hindi and Tamil
candidates per English sentence. This page covers the model choice, how to run
it on the Google GPU (Colab) or the Mac, and the chrF++ and timing baseline
(plan milestone M5; guide meeting Mon 21 Dec, baseline due Mon 28 Dec).

## Model choice

| | NLLB-200 distilled 600M (default) | IndicTrans2 en-indic distilled 200M |
|---|---|---|
| Hugging Face id | `facebook/nllb-200-distilled-600M` | `ai4bharat/indictrans2-en-indic-dist-200M` |
| Licence | CC-BY-NC 4.0; the model card calls it a research model, not for production | MIT |
| Access | Downloads with no sign-up | Gated: accept the conditions on the model page, then log in with a token |
| Extra setup | none | `pip install IndicTransToolkit`; runs the model's own code (`trust_remote_code`) |
| Config | `backend = "nllb"` | `backend = "indictrans2"` or `--backend indictrans2` |

**For Monday, use NLLB.** It needs no account and no extra package, so it is
the least likely to fail in front of the guide. Its non-commercial licence
fits an academic project; say so in the report. IndicTrans2 is wired as the
second option: it is smaller, MIT-licensed and built for Indian languages, so
it is worth comparing in Week 1 before the team fixes one model (plan task
"Choose IndicTrans2 distilled or NLLB-200 600M").

Neither model has been run with real weights in this repo's CI, and the
IndicTrans2 path is untested. If IndicTrans2 fails to load with a recent
`transformers` (it ships its own model code), try `pip install "transformers<5"`.

## How each sentence is translated

- **Baseline output:** one beam-search translation (4 beams). This is the
  chrF++ baseline.
- **N candidates:** N sampled translations (temperature 0.8, default N = 8 in
  `configs/default.toml`; deciding N is a Week 1 task). Exact repeats are
  dropped, so a sentence can have fewer than N.
- Each output goes through the Sprint 1 verifier (numbers, script, source
  copy), so the files show which candidates carry a critical flag.
- On a GPU the model runs in fp16 (`--fp32` to turn that off); on the Mac and
  CPU it runs in fp32. Sampling uses a fixed seed (`seed` in the config).

## On the Google GPU (Colab)

Open `notebooks/run_small_model_colab.ipynb` in Colab
(File > Open notebook > GitHub, paste the repo address), choose a GPU runtime
and run the cells. The notebook does the same steps as below.

On any Linux GPU machine:

```bash
git clone https://github.com/Suyash-Abhishek-Kumar/Safe_MT.git && cd Safe_MT
pip install torch transformers sentencepiece sacrebleu huggingface_hub datasets
python scripts/run_small_model.py -n 4            # the 12 demo sentences
```

## On the Mac (Apple silicon)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch transformers sentencepiece sacrebleu huggingface_hub datasets
python scripts/run_small_model.py -n 4            # uses the "mps" device
```

If a step fails on `mps`, add `--device cpu`; it is slower but works.

## The Monday demo

```bash
# 12 English sentences with numbers, negation and names, into Hindi and Tamil
python scripts/run_small_model.py --input data/samples/demo_en.txt -n 4

# one sentence through the whole pipeline: candidates, flags, router decision
python -m safe_mt translate --tgt-lang hi -n 4 --source "Take two tablets three times a day for 5 days."
```

The run prints the first sentences with their candidates and flags, and writes
everything to `runs/<date>-nllb/`.

## The chrF++ baseline

chrF++ needs reference translations, so use an evaluation set. Both sets
below are gated on Hugging Face: sign in, accept the conditions on the dataset
page, then `huggingface-cli login` (or `notebook_login()` in Colab).

```bash
python scripts/fetch_eval_data.py flores --split dev     # 997 sentences
python scripts/run_small_model.py --input data/private/flores_dev.jsonl --limit 200 -n 8
```

The data goes to `data/private/` and the results to `runs/`, both git-ignored.
FLORES+ asks that its files are not redistributed publicly, and this repo is
public, so never commit them.

`runs/<...>/baseline.md` holds the table for the first review:

- **chrF++ (beam):** the baseline number (sacrebleu chrF++, `word_order=2`;
  the signature is printed under the table).
- **chrF++ (one sample)** and **chrF++ (oracle best of N):** how much the
  candidates vary. The oracle uses the reference, so it is an upper bound,
  not a method.
- **Beam s/sent** and **N-sample s/sent:** wall-clock seconds per sentence,
  measured around `generate` with the GPU synchronised. `summary.json` also
  has the model load time, total generate seconds, the GPU name and its peak
  memory.
- **Critical flags:** share of outputs the Sprint 1 verifier marks critical.
  These are not yet checked by a native speaker.

Use the dev split only for anything you tune (proposal 10.1).

## Candidate evaluation data

| Set | Size (en, hi, ta all present) | Licence | Notes |
|---|---|---|---|
| FLORES+ (`openlanguagedata/flores_plus`) | dev 997, devtest 1012 | CC BY-SA 4.0 | Gated. Not for training. Do not redistribute publicly. Wikipedia-style text. |
| IN22-Gen (`ai4bharat/IN22-Gen`) | 1024 | CC BY 4.0 | Gated. 13 domains including health, legal, government. From the IndicTrans2 group, so mention that when comparing it with NLLB. |

Neither set targets critical content, so few sentences have numbers or
negation. The project's own 200 sentences per language (proposal section 8)
are still needed for E1 to E5; these sets give the general-quality baseline.
`fetch_eval_data.py in22` downloads IN22-Gen in the same format.

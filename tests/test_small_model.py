"""The small-model runner and chrF++, with a fake translator (no weights)."""

import json

import pytest

from safe_mt.eval.small_model import (Example, baseline_markdown, load_examples, run_language,
                                      summarise, write_outputs)
from safe_mt.pipeline.translate import dedupe, make_translator

sacrebleu = pytest.importorskip("sacrebleu")
from safe_mt.eval.chrf import corpus_chrfpp, sentence_chrfpp, signature  # noqa: E402


class FakeTranslator:
    """Echoes a fixed Hindi sentence per source; counts generate time."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.generate_seconds = 0.0
        self.calls = []

    def translate_batch(self, sources, src_lang, tgt_lang, n=1):
        self.calls.append((len(sources), n))
        self.generate_seconds += 0.5
        return [[self.outputs[s]] + [self.outputs[s] + f" {i}" for i in range(1, n)] for s in sources]


SRC = {
    "The fee is 2,500 rupees.": "फीस 2,500 रुपये है।",
    "Take two tablets.": "दो गोलियां लें।",
}


def test_chrfpp_basics():
    assert corpus_chrfpp(["फीस 2,500 रुपये है।"], ["फीस 2,500 रुपये है।"]) == 100.0
    assert sentence_chrfpp("abc", "xyz") < 10
    assert "nw:2" in signature()  # word bigrams: chrF++, not plain chrF
    with pytest.raises(ValueError):
        corpus_chrfpp(["a"], [])


def test_load_examples_txt_and_jsonl(tmp_path):
    txt = tmp_path / "a.txt"
    txt.write_text("# comment\nOne.\n\nTwo.\n", encoding="utf-8")
    assert [e.source for e in load_examples(txt)] == ["One.", "Two."]
    jl = tmp_path / "b.jsonl"
    jl.write_text(json.dumps({"id": "x", "source": "One.", "refs": {"hi": "एक।"}}, ensure_ascii=False) + "\n",
                  encoding="utf-8")
    ex = load_examples(jl)
    assert ex[0].id == "x" and ex[0].refs["hi"] == "एक।"
    assert len(load_examples(txt, limit=1)) == 1


def test_run_language_with_references(tmp_path):
    examples = [Example(str(i), s, {"hi": t}) for i, (s, t) in enumerate(SRC.items())]
    fake = FakeTranslator(SRC)
    rows, summary = run_language(fake, examples, "hi", n=3, batch_size=8, log=lambda *_: None)
    assert [r["beam"] for r in rows] == list(SRC.values())
    assert all(len(r["candidates"]) == 3 for r in rows)
    assert summary["chrfpp_beam"] == 100.0
    assert summary["chrfpp_oracle_best_of_n"] == 100.0
    assert summary["beam_critical_rate"] == 0.0
    assert summary["timing"]["beam_generate_seconds"] == 0.5
    # One beam call, then the sampled calls.
    assert fake.calls[0] == (2, 1) and all(c[1] == 3 for c in fake.calls[1:])

    out = write_outputs(tmp_path / "run", {"model": "fake", "device": {"device": "cpu"}}, {"hi": (rows, summary)})
    assert (out / "hi.jsonl").read_text(encoding="utf-8").count("\n") == 2
    assert "| en→hi | 100.0 |" in (out / "baseline.md").read_text(encoding="utf-8")


def test_run_language_flags_a_wrong_number():
    bad = {"The fee is 2,500 rupees.": "फीस 25,000 रुपये है।"}
    rows, summary = run_language(FakeTranslator(bad), [Example("0", "The fee is 2,500 rupees.")], "hi", n=2,
                                 log=lambda *_: None)
    assert rows[0]["beam_check"]["critical"]
    assert "critical:number_mismatch" in rows[0]["beam_check"]["flags"]
    assert summary["chrfpp_beam"] is None  # no references
    assert summary["beam_critical_rate"] == 1.0


def test_summarise_and_markdown_without_rows():
    s = summarise([], "ta", 4)
    assert s["chrfpp_beam"] is None
    assert "en→ta" in baseline_markdown({"model": "m"}, [s])


def test_dedupe_and_unknown_backend():
    assert dedupe(["a", "b", "a"]) == ["a", "b"]
    with pytest.raises(ValueError):
        make_translator({}, backend="gpt")


@pytest.mark.models
def test_nllb_translates_a_sentence():  # pragma: no cover - needs weights
    tr = make_translator({}, backend="nllb")
    out = tr.translate("The fee is 2,500 rupees.", "en", "hi", n=2)
    assert out and all(o.strip() for o in out)

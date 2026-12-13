from safe_mt.config import load_config
from safe_mt.verifier import Verifier


def test_default_verifier_combines_checks():
    v = Verifier.default(load_config())
    report = v.verify("The fee is 2,500 rupees.", "The fee is 25,000 rupees.", "en", "hi")
    cats = {f.category for f in report.flags}
    assert {"number_mismatch", "wrong_script", "source_copy"} <= cats
    assert report.is_critical
    assert report.max_severity.value == "critical"
    d = report.to_dict()
    assert d["is_critical"] and d["flags"]


def test_clean_translation_has_no_flags():
    v = Verifier.default()
    report = v.verify("The fee is 2,500 rupees.", "फीस 2,500 रुपये है।", "en", "hi")
    assert report.flags == []
    assert not report.is_critical
    assert report.max_severity is None


def test_examples_file(tmp_path):
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "data" / "examples" / "examples.jsonl"
    v = Verifier.default(load_config())
    for line in path.read_text(encoding="utf-8").splitlines():
        ex = json.loads(line)
        report = v.verify(ex["source"], ex["candidate"], ex["src_lang"], ex["tgt_lang"])
        got = sorted({f.category for f in report.flags})
        assert got == sorted(ex["expected_flags"]), ex["id"]


def test_pipeline_switches_away_from_a_number_error():
    from safe_mt.pipeline.pipeline import SafeMTPipeline
    from safe_mt.pipeline.qe import FixedQE
    from safe_mt.pipeline.router import Decision, Router
    from safe_mt.pipeline.translate import FixedTranslator

    candidates = ["फीस 25,000 रुपये है।", "फीस 2,500 रुपये है।"]
    pipe = SafeMTPipeline(FixedTranslator(candidates), verifier=Verifier.default(),
                          qe=FixedQE([0.92, 0.88]), router=Router(qe_threshold=0.8))
    res = pipe.run("The fee is 2,500 rupees.", "en", "hi", n=2)
    assert res.route.decision is Decision.SWITCH
    assert res.output == "फीस 2,500 रुपये है।"

    # The QE-only baseline keeps the wrong one.
    pipe.router = Router(qe_threshold=0.8, use_verifier=False)
    res = pipe.run("The fee is 2,500 rupees.", "en", "hi", n=2)
    assert res.output == "फीस 25,000 रुपये है।"

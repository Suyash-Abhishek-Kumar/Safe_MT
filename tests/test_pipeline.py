from safe_mt.pipeline.pipeline import SafeMTPipeline
from safe_mt.pipeline.qe import FixedQE
from safe_mt.pipeline.router import Decision, Router
from safe_mt.pipeline.translate import FixedTranslator
from safe_mt.types import Flag, Severity
from safe_mt.verifier import Verifier


class AlwaysCritical:
    name = "always"

    def run(self, source, candidate, src_lang, tgt_lang):
        return [Flag(self.name, "test", Severity.CRITICAL, "always fires")]


def test_pipeline_accepts_with_no_checks():
    pipe = SafeMTPipeline(FixedTranslator(["a", "b"]), qe=FixedQE([0.9, 0.8]), router=Router(0.5))
    res = pipe.run("src", "en", "hi", n=2)
    assert res.route.decision is Decision.ACCEPT
    assert res.output == "a"


def test_pipeline_defers_without_large_model():
    pipe = SafeMTPipeline(FixedTranslator(["a", "b"]), verifier=Verifier([AlwaysCritical()]),
                          qe=FixedQE([0.9, 0.8]), router=Router(0.5))
    res = pipe.run("src", "en", "hi", n=2)
    assert res.route.decision is Decision.DEFER
    assert res.output is None
    assert res.notes
    assert res.to_dict()["decision"] == "defer"

from safe_mt.pipeline.router import Decision, Router, select
from safe_mt.types import Flag, Severity, VerifierReport


def _report(critical: bool) -> VerifierReport:
    r = VerifierReport("src", "cand", "en", "hi")
    if critical:
        r.flags.append(Flag("numbers", "number_mismatch", Severity.CRITICAL, "test"))
    return r


def test_accepts_top_candidate_when_clean():
    res = Router(qe_threshold=0.5).route([0.6, 0.9], [_report(False), _report(False)])
    assert res.decision is Decision.ACCEPT
    assert res.chosen_index == 1


def test_switches_when_top_candidate_is_critical():
    res = Router(qe_threshold=0.5).route([0.6, 0.9], [_report(False), _report(True)])
    assert res.decision is Decision.SWITCH
    assert res.chosen_index == 0


def test_defers_when_every_candidate_is_critical():
    res = Router(qe_threshold=0.5).route([0.6, 0.9], [_report(True), _report(True)])
    assert res.decision is Decision.DEFER
    assert res.chosen_index is None


def test_qe_only_baseline_ignores_verifier():
    res = Router(qe_threshold=0.5, use_verifier=False).route([0.6, 0.9], [_report(False), _report(True)])
    assert res.decision is Decision.ACCEPT
    assert res.chosen_index == 1


def test_defers_on_low_qe():
    res = Router(qe_threshold=0.95).route([0.6, 0.9], [_report(False), _report(False)])
    assert res.decision is Decision.DEFER


def test_no_candidates_defers():
    assert Router().route([]).decision is Decision.DEFER


def test_select_modes():
    qe = [0.2, 0.9, 0.5]
    reports = [_report(False), _report(True), _report(False)]
    assert select(qe, reports, "qe_only") == 1
    assert select(qe, reports, "qe_gate") == 2
    assert select(qe, [_report(True)] * 3, "qe_gate") == 1  # all flagged: best QE
    assert select(qe, reports, "random", seed=0) in {0, 1, 2}
    assert select([], None, "qe_only") is None

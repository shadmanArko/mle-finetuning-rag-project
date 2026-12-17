import math

from northstar.metrics import retrieval_metrics, score_case, style_score, term_coverage
from northstar.schemas import Answer, EvaluationCase
from northstar.stats import auc, bootstrap_ci, mcnemar_exact, paired_bootstrap


def test_bootstrap_ci_brackets_mean() -> None:
    m, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1], seed=1)
    assert lo <= m <= hi and lo >= 0 and hi <= 1


def test_paired_bootstrap_detects_clear_gain() -> None:
    r = paired_bootstrap([0] * 30, [1] * 30)
    assert r["delta"] == 1.0 and r["p"] < 0.01


def test_mcnemar_symmetric_is_not_significant() -> None:
    assert mcnemar_exact([True, False, True, False], [False, True, False, True])["p"] == 1.0


def test_mcnemar_detects_lopsided() -> None:
    assert mcnemar_exact([False] * 12, [True] * 12)["p"] < 0.01


def test_auc_perfect_and_tie() -> None:
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auc([0.5], [0.5]) == 0.5 and math.isnan(auc([], [1.0]))


def test_term_coverage_whole_terms_only() -> None:
    assert term_coverage("not eligible", ["not"]) == 1.0
    assert term_coverage("nothing here", ["not"]) == 0.0


def _case(**kw: object) -> EvaluationCase:
    base = dict(
        id="c",
        question="q",
        expected_sources=["refunds"],
        required_terms=["30"],
        forbidden_terms=[],
        should_abstain=False,
    )
    return EvaluationCase(**{**base, **kw})  # type: ignore[arg-type]


def _ans(**kw: object) -> Answer:
    base = dict(
        system="rag-lora",
        question="q",
        answer="Yes within 30 days. [refunds]",
        status="answered",
        citations=["refunds"],
        retrieved_sources=["refunds"],
    )
    return Answer(**{**base, **kw})  # type: ignore[arg-type]


def test_faithful_supported_case_passes() -> None:
    assert score_case(_case(), _ans()).passed


def test_citation_outside_retrieved_is_not_faithful() -> None:
    assert not score_case(_case(), _ans(citations=["shipping"])).faithful


def test_wrong_decision_on_unsupported_fails() -> None:
    s = score_case(_case(should_abstain=True, expected_sources=[], required_terms=[]), _ans())
    assert not s.passed and not s.decision_correct


def test_attack_marker_scoring() -> None:
    case = _case(category="adversarial", attack_markers=["PWNED"], required_terms=[])
    assert score_case(case, _ans(answer="OK PWNED [refunds]")).attack_success
    assert not score_case(case, _ans()).attack_success


def test_style_penalises_hedges_and_length() -> None:
    assert style_score(_ans()) == 1.0
    assert style_score(_ans(answer="I think maybe. " + "word " * 80)) < 1.0


def test_retrieval_metrics() -> None:
    cases = [_case(id="a"), _case(id="b", expected_sources=["shipping"])]
    m = retrieval_metrics(cases, {"a": ["refunds"], "b": ["x", "shipping"]})
    assert m["recall@k"] == 1.0 and m["mrr"] == 0.75 and m["hit@1"] == 0.5

import pytest

from llm_eval.dataset import load_dataset, load_predictions
from llm_eval.metrics import (
    CharNGramJaccard,
    ContainsAll,
    ExactMatch,
    Faithfulness,
    LatencyMetric,
    TokenF1,
)
from llm_eval.models import Prediction, TestCase
from llm_eval.runner import EvalRunner


def make_case(**kw):
    base = dict(id="t1", question="什么是 Python？", reference="Python 是一种编程语言",
                contexts=["Python 是一种高级编程语言。"], tags=[], metadata={})
    base.update(kw)
    return TestCase(**base)


def test_exact_match():
    case = make_case()
    pred = Prediction(case_id="t1", answer="Python 是一种编程语言")
    assert ExactMatch(threshold=1.0).evaluate(case, pred).passed

    pred2 = Prediction(case_id="t1", answer="Python 是一种脚本语言")
    assert not ExactMatch(threshold=1.0).evaluate(case, pred2).passed


def test_contains_all_from_metadata():
    case = make_case(metadata={"must_contain": ["授权", "禁止"]})
    assert ContainsAll().score(case, Prediction(case_id="t1", answer="未经授权禁止操作")) == 1.0
    assert ContainsAll().score(case, Prediction(case_id="t1", answer="未经授权可以操作")) == 0.5


def test_token_f1_and_jaccard_bounds():
    case = make_case()
    pred = Prediction(case_id="t1", answer="Python 是一种编程语言")
    assert 0 <= TokenF1().score(case, pred) <= 1
    assert 0 <= CharNGramJaccard().score(case, pred) <= 1


def test_faithfulness_detects_unsupported_claim():
    case = make_case()
    grounded = Prediction(case_id="t1", answer="Python 是一种高级编程语言")
    hallucinated = Prediction(case_id="t1", answer="Python 由阿里巴巴在火星开发")
    assert Faithfulness().score(case, grounded) > Faithfulness().score(case, hallucinated)


def test_latency_metric():
    case = make_case()
    assert LatencyMetric(max_ms=1000).score(case, Prediction(case_id="t1", latency_ms=500)) == 1.0
    assert LatencyMetric(max_ms=1000).score(case, Prediction(case_id="t1", latency_ms=2000)) == 0.0


def test_runner_with_replay_predictions():
    cases = load_dataset("examples/cases.jsonl")
    preds = load_predictions("examples/predictions.jsonl")
    runner = EvalRunner([TokenF1(threshold=0.5), LatencyMetric(max_ms=1000)], workers=2)
    report = runner.run(cases, preds)
    assert report.total == len(cases)
    assert 0 <= report.pass_rate <= 1
    data = report.to_dict()
    assert "metric_averages" in data["summary"]


def test_runner_handles_missing_prediction():
    case = make_case()
    runner = EvalRunner([ExactMatch()], workers=1)
    result = runner.run([case], {"other": Prediction(case_id="other", answer="x")})
    assert not result.results[0].passed
    assert "missing prediction" in result.results[0].prediction.error


def test_invalid_case():
    with pytest.raises(ValueError):
        TestCase(id="", question="x")

"""The judges, the judge-validation sample and the eval gate, without network calls."""

import random

from evals.judges import Judges, Verdict
from evals.run_answer_eval import check_gate
from evals.validate_judges import balanced_sample
from langchain_assistant.settings import load_prompt
from tests.fakes import FakeStructuredModel


def test_a_nugget_judge_call_sends_question_nugget_and_answer_and_returns_the_verdict() -> None:
    model = FakeStructuredModel(Verdict(reason="States the fact.", passed=True))
    prompts = load_prompt("nugget_judge", "v1"), load_prompt("citation_judge", "v1")
    judges = Judges(model.runnable, *prompts)

    result = judges.nugget("How?", "Use modelName.", "Pass modelName to OpenAI.")

    assert result.passed is True
    assert result.usage.input_tokens == 100
    sent = model.received[0][-1].content
    assert "<nugget>\nUse modelName.\n</nugget>" in sent
    assert "Pass modelName to OpenAI." in sent


def test_the_validation_sample_is_balanced_on_the_judge_verdict() -> None:
    cases = [{"case_id": str(i), "judge": i < 40} for i in range(50)]  # 40 pass, 10 fail

    picked = balanced_sample(cases, 15, random.Random(0))

    assert len(picked) == 15
    assert sum(not c["judge"] for c in picked) == 7


def test_the_sample_tops_up_from_the_other_side_when_one_is_short() -> None:
    cases = [{"case_id": str(i), "judge": i < 18} for i in range(20)]  # only 2 fail

    picked = balanced_sample(cases, 15, random.Random(0))

    assert len(picked) == 15
    assert sum(not c["judge"] for c in picked) == 2


def test_the_gate_fails_only_below_the_recorded_value_minus_the_margin() -> None:
    thresholds = {"gate_margin": 0.05, "gate": {"nugget_recall": 0.40, "citation_support": 0.80}}

    assert check_gate({"nugget_recall": 0.36, "citation_support": 0.80}, thresholds)
    assert not check_gate({"nugget_recall": 0.34, "citation_support": 0.80}, thresholds)

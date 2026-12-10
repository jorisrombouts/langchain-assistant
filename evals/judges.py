"""Binary LLM judges for answer quality, on a different vendor than the answer model.

Nugget judge: does the answer contain this fact? Citation judge: does chunk n support the
sentence that cites it? Both return pass/fail plus a one-line reason.
"""

from typing import Any

from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from langchain_assistant.graph import TokenUsage, build_messages, parse_reply
from langchain_assistant.settings import Prompt, Settings, load_prompt


class Verdict(BaseModel):
    reason: str = Field(description="One short sentence; written before the decision.")
    passed: bool


class JudgeResult(BaseModel):
    passed: bool
    reason: str
    usage: TokenUsage


class Judges:
    """The two judges with their prompts; `model` is a chat model after
    `.with_structured_output(Verdict, include_raw=True)`."""

    def __init__(self, model: Runnable[Any, Any], nugget: Prompt, citation: Prompt) -> None:
        self._model = model
        self.nugget_prompt = nugget
        self.citation_prompt = citation

    def nugget(self, question: str, nugget: str, answer: str) -> JudgeResult:
        prompt = self.nugget_prompt
        return self._judge(build_messages(prompt, question=question, nugget=nugget, answer=answer))

    def citation(self, claim: str, source: str, marker: int) -> JudgeResult:
        """`marker` is n in [n]: the judge checks only the parts of `claim` that cite it."""
        prompt = self.citation_prompt
        messages = build_messages(prompt, claim=claim, source=source, marker=str(marker))
        return self._judge(messages)

    def _judge(self, messages: list[Any]) -> JudgeResult:
        verdict, usage = parse_reply(self._model.invoke(messages), Verdict)
        return JudgeResult(passed=verdict.passed, reason=verdict.reason, usage=usage)


def build_judges(settings: Settings) -> Judges:
    if settings.openai_api_key is None:
        raise SystemExit("OPENAI_API_KEY is not set; the judges need it.")
    model = ChatOpenAI(
        model=settings.judge_model,
        api_key=settings.openai_api_key,
        max_completion_tokens=512,
        timeout=settings.request_timeout_s,
        max_retries=settings.max_retries,
    )
    structured = model.with_structured_output(Verdict, method="json_schema", include_raw=True)
    return Judges(
        structured,
        load_prompt("nugget_judge", settings.nugget_judge_prompt_version),
        load_prompt("citation_judge", settings.citation_judge_prompt_version),
    )

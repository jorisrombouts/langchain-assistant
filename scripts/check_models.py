"""Manual M0 check: both chat models return structured output; does Haiku take a temperature?

Needs ANTHROPIC_API_KEY and OPENAI_API_KEY in `.env`. Not a test and not run in CI.
Run: uv run python scripts/check_models.py
"""

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from langchain_assistant.settings import Settings


class Capital(BaseModel):
    country: str
    capital: str


PROMPT = "What is the capital of Belgium? Reply in the requested structure."


def try_structured(name: str, model: BaseChatModel) -> None:
    try:
        result = model.with_structured_output(Capital, method="json_schema").invoke(PROMPT)
        print(f"{name}: OK -> {result!r}")
    except Exception as error:  # a manual probe: report any failure and keep going
        print(f"{name}: FAILED -> {type(error).__name__}: {error}")


def main() -> None:
    settings = Settings()
    if settings.anthropic_api_key is None or settings.openai_api_key is None:
        raise SystemExit("Set ANTHROPIC_API_KEY and OPENAI_API_KEY in .env first.")

    haiku = ChatAnthropic(
        model_name=settings.answer_model,
        api_key=settings.anthropic_api_key,
        max_tokens_to_sample=settings.max_output_tokens,
        default_request_timeout=settings.request_timeout_s,
        max_retries=settings.max_retries,
    )
    haiku_with_temperature = ChatAnthropic(
        model_name=settings.answer_model,
        api_key=settings.anthropic_api_key,
        max_tokens_to_sample=settings.max_output_tokens,
        temperature=0.0,
        default_request_timeout=settings.request_timeout_s,
        max_retries=settings.max_retries,
    )
    judge = ChatOpenAI(
        model=settings.judge_model,
        api_key=settings.openai_api_key,
        max_completion_tokens=settings.max_output_tokens,
        timeout=settings.request_timeout_s,
        max_retries=settings.max_retries,
    )

    try_structured(settings.answer_model, haiku)
    try_structured(f"{settings.answer_model} (temperature=0)", haiku_with_temperature)
    try_structured(settings.judge_model, judge)


if __name__ == "__main__":
    main()

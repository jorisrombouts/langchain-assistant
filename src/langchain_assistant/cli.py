"""Entry point `langchain-assistant`. The `ingest` and `chat` commands arrive in M2 and M5."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="langchain-assistant",
        description="Answer LangChain questions from a fixed corpus, with citations.",
    )
    parser.parse_args()
    parser.print_help()

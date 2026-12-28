"""Compatibility entry point for the multimodal experiment."""

from typing import Any

from openai import APIError

if __package__:
    from .visual import multimodal_rag as _implementation
else:
    from visual import multimodal_rag as _implementation


def __getattr__(name: str) -> Any:
    return getattr(_implementation, name)


if __name__ == "__main__":
    try:
        _implementation.main()
    except APIError as error:
        raise SystemExit(_implementation.api_error_message(error)) from None

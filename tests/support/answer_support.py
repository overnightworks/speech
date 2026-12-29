"""A stand-in for a function whose arguments a test does not look at."""

from __future__ import annotations

from typing import Protocol


class Answer[T](Protocol):
    """A function that takes any call and answers one value."""

    def __call__(self, *args: object, **kwargs: object) -> T:
        """Answer the call."""
        ...


def returning[T](value: T) -> Answer[T]:
    """A function that answers `value` whatever it is called with."""

    def answer(*_args: object, **_kwargs: object) -> T:
        return value

    return answer

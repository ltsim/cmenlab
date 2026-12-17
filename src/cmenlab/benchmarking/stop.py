"""Stopping rules for benchmark trials.

A trial ends at the first criterion that fires: ``max_epoch``, ``max_fe`` (exact), ``max_time``
(wall-clock seconds, checked once per epoch) and ``max_early_stop`` (consecutive epochs without
improvement of the global best).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_INT_FIELDS = ("max_epoch", "max_fe", "max_early_stop")
# Inclusive bounds of each criterion.
_INT_RANGES: dict[str, tuple[int, int]] = {
    "max_epoch": (1, 10_000_000),
    "max_fe": (10, 1_000_000_000),
    "max_early_stop": (1, 100_000),
}
_TIME_RANGE: tuple[float, float] = (0.1, 1_000_000.0)


def _check_int_range(name: str, value: object) -> int | None:
    if value is None:
        return None
    low, high = _INT_RANGES[name]
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an int in [{low}, {high}] or None, got {value!r}")
    return value


@dataclass(frozen=True)
class Stop:
    """Optional stopping criteria; the first criterion reached ends a trial."""

    max_epoch: int | None = None
    max_fe: int | None = None
    max_time: float | None = None
    max_early_stop: int | None = None

    def __post_init__(self) -> None:
        for name in _INT_FIELDS:
            _check_int_range(name, getattr(self, name))
        if self.max_time is not None:
            if isinstance(self.max_time, bool) or not isinstance(self.max_time, (int, float)):
                raise TypeError(f"max_time must be a number of seconds, got {self.max_time!r}")
            low, high = _TIME_RANGE
            if not low <= self.max_time <= high:
                raise ValueError(f"max_time must be in [{low}, {high}] seconds, got {self.max_time!r}")
        if self.to_termination() == {}:
            raise ValueError("Stop needs at least one of max_epoch, max_fe, max_time, max_early_stop")

    def to_termination(self) -> dict[str, int | float]:
        """Return the termination dict, containing only the criteria that are set."""
        out: dict[str, int | float] = {}
        for name in (*_INT_FIELDS, "max_time"):
            value = getattr(self, name)
            if value is not None:
                out[name] = float(value) if name == "max_time" else value
        return out

    @classmethod
    def coerce(cls, value: Stop | Mapping[str, object] | None) -> Stop | None:
        """Accept a ``Stop``, a plain mapping with the same keys, or ``None``."""
        if value is None or isinstance(value, Stop):
            return value
        if not isinstance(value, Mapping):
            raise TypeError(f"stop must be a Stop, a mapping or None, got {type(value).__name__}")
        unknown = set(value) - {"max_epoch", "max_fe", "max_time", "max_early_stop"}
        if unknown:
            raise ValueError(f"Unknown stop keys: {sorted(unknown)}")
        raw: dict[str, Any] = dict(value)
        return cls(**raw)


__all__ = ["Stop"]

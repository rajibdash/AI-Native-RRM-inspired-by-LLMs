from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    output_fields: tuple[str, ...]


class TaskRegistry:
    """Registry for the four implemented task action schemas; PRACH is not registered."""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskSpec] = {}
        self._validators: dict[str, Callable] = {}
        for spec in (
            TaskSpec("PDCCH", "UE admission, CCE aggregation, then aligned CCE start",
                     ("ue", "aggregation", "start_cce")),
            TaskSpec("PDSCH", "One downlink data allocation", ("ue", "start_prb", "prb_count", "mcs", "symbols")),
            TaskSpec("PUSCH", "One uplink data allocation", ("ue", "start_prb", "prb_count", "mcs", "symbols")),
            TaskSpec("PUCCH", "One pending uplink-control allocation", ("ue", "prb")),
        ):
            self.register(spec)

    def register(self, spec: TaskSpec, validator: Callable | None = None) -> None:
        if spec.name in self._tasks:
            raise ValueError(f"task already registered: {spec.name}")
        self._tasks[spec.name] = spec
        if validator is not None:
            self._validators[spec.name] = validator

    def validate_extensions(self, config, observation, decision) -> str | None:
        for name, validator in self._validators.items():
            reason = validator(config, observation, decision)
            if reason:
                return f"{name} extension rejected action: {reason}"
        return None

    def get(self, name: str) -> TaskSpec:
        return self._tasks[name]

    def names(self) -> tuple[str, ...]:
        return tuple(self._tasks)

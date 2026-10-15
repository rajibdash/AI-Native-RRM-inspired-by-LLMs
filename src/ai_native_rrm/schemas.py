from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True)
class UEConfig:
    ue_id: str
    priority: int = 1
    cqi: int = 10
    power_headroom_db: float = 10.0
    dl_buffer_bytes: int = 0
    ul_buffer_bytes: int = 0
    pending_pucch: bool = False

    def __post_init__(self) -> None:
        if not self.ue_id:
            raise ValueError("ue_id must not be empty")
        if not 0 <= self.priority <= 3:
            raise ValueError("priority must be between 0 and 3")
        if not 1 <= self.cqi <= 15:
            raise ValueError("cqi must be between 1 and 15")
        if not isfinite(self.power_headroom_db) or not -40 <= self.power_headroom_db <= 40:
            raise ValueError("power_headroom_db must be finite and between -40 and 40 dB")
        if self.dl_buffer_bytes < 0 or self.ul_buffer_bytes < 0:
            raise ValueError("buffers are non-negative byte counts")


@dataclass(frozen=True)
class CellConfig:
    ues: tuple[UEConfig, ...]
    dl_prbs: int = 24
    ul_prbs: int = 24
    cce_count: int = 16
    max_mcs: int = 15
    symbols_per_slot: int = 14
    duplex: str = "FDD"
    tdd_pattern: tuple[str, ...] = ("DL", "UL", "BOTH")
    max_context_tokens: int = 256

    def __post_init__(self) -> None:
        if len(self.ues) > 8:
            raise ValueError("at most 8 UEs are supported by the bounded prototype vocabulary")
        if len({ue.ue_id for ue in self.ues}) != len(self.ues):
            raise ValueError("UE identifiers must be unique")
        if not 1 <= self.dl_prbs <= 128 or not 1 <= self.ul_prbs <= 128:
            raise ValueError("DL/UL PRB pools must be between 1 and 128 PRBs")
        if not 1 <= self.cce_count <= 64:
            raise ValueError("cce_count must be between 1 and 64")
        if not 0 <= self.max_mcs <= 15:
            raise ValueError("max_mcs must be between 0 and 15")
        if not 1 <= self.symbols_per_slot <= 14:
            raise ValueError("symbols_per_slot must be between 1 and 14")
        if self.duplex not in {"FDD", "TDD"}:
            raise ValueError("duplex must be FDD or TDD")
        if not self.tdd_pattern or any(d not in {"DL", "UL", "BOTH"} for d in self.tdd_pattern):
            raise ValueError("TDD pattern entries must be DL, UL, or BOTH")
        if self.max_context_tokens < 8:
            raise ValueError("max_context_tokens must be at least 8")

    def direction(self, slot: int) -> str:
        if self.duplex == "FDD":
            return "BOTH"
        return self.tdd_pattern[slot % len(self.tdd_pattern)]


@dataclass(frozen=True)
class Observation:
    slot: int
    ues: tuple[UEConfig, ...]


@dataclass(frozen=True)
class PdcchGrant:
    ue_id: str
    aggregation: int
    start_cce: int


@dataclass(frozen=True)
class DataGrant:
    ue_id: str
    start_prb: int
    prb_count: int
    mcs: int
    symbols: int


@dataclass(frozen=True)
class PucchGrant:
    ue_id: str
    prb: int


@dataclass(frozen=True)
class Decision:
    pdcch: PdcchGrant | None = None
    pdsch: DataGrant | None = None
    pusch: DataGrant | None = None
    pucch: PucchGrant | None = None


@dataclass
class SchedulerState:
    history: list[Decision] = field(default_factory=list)


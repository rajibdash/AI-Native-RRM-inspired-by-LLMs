from __future__ import annotations

import random
from dataclasses import dataclass

from .agent import UnifiedAgent
from .constraints import validate_decision
from .schemas import CellConfig, DataGrant, Decision, Observation, SchedulerState, UEConfig


@dataclass(frozen=True)
class SlotResult:
    observation: Observation
    decision: Decision
    dl_served_bytes: int
    ul_served_bytes: int
    feasible: bool
    policy_status: str = "baseline"
    policy_reason: str = ""


class SyntheticCell:
    """Seeded queue/channel toy model; PRB capacity is a deliberately simple proxy."""

    def __init__(self, config: CellConfig, seed: int = 0, traffic_bytes: int = 1200) -> None:
        self.config = config
        self.random = random.Random(seed)
        self.traffic_bytes = traffic_bytes
        self.ues = list(config.ues)
        self.slot = 0

    def observation(self) -> Observation:
        refreshed = []
        for ue in self.ues:
            dl = min(100_000, ue.dl_buffer_bytes + self.random.randint(0, self.traffic_bytes))
            ul = min(100_000, ue.ul_buffer_bytes + self.random.randint(0, self.traffic_bytes))
            refreshed.append(UEConfig(
                ue.ue_id, ue.priority, self.random.randint(4, 15),
                float(self.random.randint(-10, 20)), dl, ul,
                ue.pending_pucch or self.random.random() < 0.2,
            ))
        self.ues = refreshed
        return Observation(self.slot, tuple(refreshed))

    @staticmethod
    def _capacity(grant: DataGrant | None) -> int:
        if grant is None:
            return 0
        return grant.prb_count * grant.symbols * (grant.mcs + 1) * 10

    def apply(self, observation: Observation, decision: Decision) -> SlotResult:
        validation = validate_decision(self.config, observation, decision)
        if not validation.valid:
            raise ValueError(f"refusing to apply invalid decision: {validation.reason}")
        dl = self._capacity(decision.pdsch)
        ul = self._capacity(decision.pusch)
        by_id = {ue.ue_id: ue for ue in observation.ues}
        updated = []
        for ue in observation.ues:
            updated.append(UEConfig(
                ue.ue_id, ue.priority, ue.cqi, ue.power_headroom_db,
                max(0, ue.dl_buffer_bytes - (min(dl, ue.dl_buffer_bytes) if decision.pdsch and decision.pdsch.ue_id == ue.ue_id else 0)),
                max(0, ue.ul_buffer_bytes - (min(ul, ue.ul_buffer_bytes) if decision.pusch and decision.pusch.ue_id == ue.ue_id else 0)),
                False if decision.pucch and decision.pucch.ue_id == ue.ue_id else ue.pending_pucch,
            ))
        self.ues = updated
        result = SlotResult(observation, decision, min(dl, by_id[decision.pdsch.ue_id].dl_buffer_bytes) if decision.pdsch else 0,
                            min(ul, by_id[decision.pusch.ue_id].ul_buffer_bytes) if decision.pusch else 0, True)
        self.slot += 1
        return result


def default_config() -> CellConfig:
    return CellConfig(ues=tuple(UEConfig(f"ue-{i}", priority=i % 4) for i in range(4)))


def run_episode(config: CellConfig, agent: UnifiedAgent, seed: int, slots: int = 8,
                traffic_bytes: int = 1200) -> list[SlotResult]:
    cell = SyntheticCell(config, seed, traffic_bytes)
    state = SchedulerState()
    results = []
    for _ in range(slots):
        observation = cell.observation()
        result = agent.decide(observation, state)
        applied = cell.apply(observation, result.decision)
        applied = SlotResult(applied.observation, applied.decision, applied.dl_served_bytes,
                             applied.ul_served_bytes, applied.feasible, result.status, result.reason)
        agent.record_applied(result, state, observation.slot)
        results.append(applied)
    return results

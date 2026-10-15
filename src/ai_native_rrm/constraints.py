from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .schemas import CellConfig, Decision, Observation

AGGREGATION_LEVELS = (1, 2, 4, 8, 16)


@dataclass(frozen=True)
class Validation:
    valid: bool
    reason: str


def validate_decision(config: CellConfig, observation: Observation, decision: Decision) -> Validation:
    users = {ue.ue_id: ue for ue in observation.ues}
    direction = config.direction(observation.slot)
    if any(ue_id not in {ue.ue_id for ue in config.ues} for ue_id in users):
        return Validation(False, "observation contains an unknown UE")
    if len(users) != len(observation.ues):
        return Validation(False, "observation contains duplicate UE identifiers")
    if decision.pdcch is not None:
        grant = decision.pdcch
        if not isinstance(grant.ue_id, str):
            return Validation(False, "PDCCH UE identifier must be a string")
        if any(not isinstance(value, int) or isinstance(value, bool)
               for value in (grant.aggregation, grant.start_cce)):
            return Validation(False, "PDCCH CCE values must be integers")
        if grant.ue_id not in users or not users[grant.ue_id].dl_buffer_bytes:
            return Validation(False, "PDCCH must select an eligible UE with downlink data")
        if grant.aggregation not in AGGREGATION_LEVELS:
            return Validation(False, "unsupported CCE aggregation level")
        if grant.start_cce < 0 or grant.start_cce % grant.aggregation:
            return Validation(False, "CCE start must be non-negative and aggregation-aligned")
        if grant.start_cce + grant.aggregation > config.cce_count:
            return Validation(False, "CCE allocation exceeds the control pool")
    if decision.pdsch is not None:
        grant = decision.pdsch
        if not isinstance(grant.ue_id, str):
            return Validation(False, "PDSCH UE identifier must be a string")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in (
            grant.start_prb, grant.prb_count, grant.mcs, grant.symbols,
        )):
            return Validation(False, "PDSCH allocation values must be integers")
        if direction not in {"DL", "BOTH"}:
            return Validation(False, "downlink is not available in this slot")
        if grant.ue_id not in users or not users[grant.ue_id].dl_buffer_bytes:
            return Validation(False, "PDSCH requires an eligible UE with downlink data")
        if decision.pdcch is None or decision.pdcch.ue_id != grant.ue_id:
            return Validation(False, "PDSCH requires matching PDCCH admission for the same UE")
    elif decision.pdcch is not None:
        return Validation(False, "PDCCH admission must be coupled to a downlink data grant")
    if decision.pusch is not None:
        grant = decision.pusch
        if not isinstance(grant.ue_id, str):
            return Validation(False, "PUSCH UE identifier must be a string")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in (
            grant.start_prb, grant.prb_count, grant.mcs, grant.symbols,
        )):
            return Validation(False, "PUSCH allocation values must be integers")
        if direction not in {"UL", "BOTH"}:
            return Validation(False, "uplink is not available in this slot")
        if grant.ue_id not in users or not users[grant.ue_id].ul_buffer_bytes:
            return Validation(False, "PUSCH requires an eligible UE with uplink data")
    dl_ranges: list[tuple[int, int]] = []
    ul_ranges: list[tuple[int, int]] = []
    for name, grant, pool, target in (
        ("PDSCH", decision.pdsch, config.dl_prbs, dl_ranges),
        ("PUSCH", decision.pusch, config.ul_prbs, ul_ranges),
    ):
        if grant is None:
            continue
        if (grant.start_prb < 0 or grant.prb_count < 1 or grant.start_prb + grant.prb_count > pool
                or not 0 <= grant.mcs <= config.max_mcs
                or not 1 <= grant.symbols <= config.symbols_per_slot):
            return Validation(False, f"{name} allocation is outside configured PRB/MCS/symbol bounds")
        if not isfinite(users[grant.ue_id].power_headroom_db):
            return Validation(False, f"{name} UE has a nonfinite power-headroom input")
        target.append((grant.start_prb, grant.start_prb + grant.prb_count))
    if decision.pucch is not None:
        grant = decision.pucch
        if not isinstance(grant.ue_id, str):
            return Validation(False, "PUCCH UE identifier must be a string")
        if not isinstance(grant.prb, int) or isinstance(grant.prb, bool):
            return Validation(False, "PUCCH PRB must be an integer")
        if direction not in {"UL", "BOTH"}:
            return Validation(False, "PUCCH is not available in this slot")
        if grant.ue_id not in users or not users[grant.ue_id].pending_pucch:
            return Validation(False, "PUCCH requires a UE with pending control")
        if not 0 <= grant.prb < config.ul_prbs:
            return Validation(False, "PUCCH PRB is outside the uplink pool")
        ul_ranges.append((grant.prb, grant.prb + 1))
    for ranges in dl_ranges, ul_ranges:
        ordered = sorted(ranges)
        if any(current[0] < previous[1] for previous, current in zip(ordered, ordered[1:])):
            return Validation(False, "data/control allocations overlap in a shared resource pool")
    return Validation(True, "accepted")

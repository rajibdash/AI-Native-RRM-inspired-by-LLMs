from __future__ import annotations

from .constraints import AGGREGATION_LEVELS, validate_decision
from .schemas import CellConfig, DataGrant, Decision, Observation, PdcchGrant, PucchGrant


def _priority_order(ues):
    return sorted(ues, key=lambda ue: (-ue.priority, -ue.dl_buffer_bytes - ue.ul_buffer_bytes, ue.ue_id))


def baseline_decision(config: CellConfig, observation: Observation) -> Decision:
    direction = config.direction(observation.slot)
    eligible = _priority_order(observation.ues)
    pdsch = pusch = pucch = pdcch = None
    dl_ue = next((ue for ue in eligible if ue.dl_buffer_bytes), None)
    if dl_ue and direction in {"DL", "BOTH"}:
        aggregation = next((level for level in (4, 2, 1, 8, 16) if level <= config.cce_count), None)
        if aggregation is not None:
            pdcch = PdcchGrant(dl_ue.ue_id, aggregation, 0)
            pdsch = DataGrant(dl_ue.ue_id, 0, min(config.dl_prbs, 4),
                              min(config.max_mcs, max(0, dl_ue.cqi - 1)), config.symbols_per_slot)
    if direction in {"UL", "BOTH"}:
        ul_ue = next((ue for ue in eligible if ue.ul_buffer_bytes), None)
        if ul_ue:
            pusch = DataGrant(ul_ue.ue_id, 0, min(config.ul_prbs, 4),
                              min(config.max_mcs, max(0, ul_ue.cqi - 1)), config.symbols_per_slot)
        control_ue = next((ue for ue in eligible if ue.pending_pucch), None)
        if control_ue and config.ul_prbs > (pusch.prb_count if pusch else 0):
            pucch = PucchGrant(control_ue.ue_id, config.ul_prbs - 1)
    result = Decision(pdcch, pdsch, pusch, pucch)
    if validate_decision(config, observation, result).valid:
        return result
    return Decision()


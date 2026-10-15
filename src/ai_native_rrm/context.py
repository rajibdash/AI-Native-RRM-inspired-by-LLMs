from __future__ import annotations

from .schemas import CellConfig, Decision, Observation, PdcchGrant, SchedulerState
from .tokenizer import Vocabulary, float_tokens, integer_tokens, offset_tokens


def _field(name: str, value: int | float | str) -> list[str]:
    tokens = [f"K:{name}"]
    if isinstance(value, bool):
        return tokens + ["PENDING" if value else "CLEAR"]
    if isinstance(value, int):
        return tokens + integer_tokens(value)
    if isinstance(value, float):
        return tokens + float_tokens(value)
    return tokens + [value]


def action_tokens(decision: Decision, config: CellConfig) -> list[str]:
    ue_index = {ue.ue_id: index for index, ue in enumerate(sorted(config.ues, key=lambda item: item.ue_id))}

    def ue(value: str | None) -> str:
        if value is None or value not in ue_index:
            return "NOOP"
        return f"UE{ue_index[value]}"

    result: list[str] = []
    if decision.pdcch is None:
        result += ["PDCCH", "NOOP", "NOOP", "NOOP"]
    else:
        grant = decision.pdcch
        result += ["PDCCH", ue(grant.ue_id), f"AGG{grant.aggregation}", f"CCE{grant.start_cce}"]
    for task, grant in (("PDSCH", decision.pdsch), ("PUSCH", decision.pusch)):
        if grant is None:
            result += [task, "NOOP", "NOOP", "NOOP", "NOOP", "NOOP"]
        else:
            result += [task, ue(grant.ue_id), f"PRB{grant.start_prb}", f"LEN{grant.prb_count}",
                       f"MCS{grant.mcs}", f"SYM{grant.symbols}"]
    if decision.pucch is None:
        result += ["PUCCH", "NOOP", "NOOP"]
    else:
        result += ["PUCCH", ue(decision.pucch.ue_id), f"PRB{decision.pucch.prb}"]
    return result


def parse_action(tokens: list[str], config: CellConfig) -> Decision:
    expected_length = 4 + 6 + 6 + 3
    if len(tokens) != expected_length or tokens[:1] != ["PDCCH"] or tokens[4:5] != ["PDSCH"] \
            or tokens[10:11] != ["PUSCH"] or tokens[16:17] != ["PUCCH"]:
        raise ValueError("model output does not match the fixed action grammar")
    users = sorted(config.ues, key=lambda item: item.ue_id)

    def get_ue(token: str) -> str | None:
        if token == "NOOP":
            return None
        if token.startswith("UE") and token[2:].isdigit() and int(token[2:]) < len(users):
            return users[int(token[2:])].ue_id
        raise ValueError("invalid UE token")

    def number(token: str, prefix: str) -> int:
        if not token.startswith(prefix) or not token[len(prefix):].isdigit():
            raise ValueError(f"invalid {prefix} action token")
        return int(token[len(prefix):])

    def empty(fields: list[str]) -> bool:
        return all(value == "NOOP" for value in fields)

    c_ue, agg, cce = tokens[1:4]
    if c_ue == "NOOP":
        if not empty([agg, cce]):
            raise ValueError("PDCCH no-op fields must all be NOOP")
        pdcch = None
    else:
        pdcch = PdcchGrant(get_ue(c_ue), number(agg, "AGG"), number(cce, "CCE"))

    def data(fields: list[str]):
        from .schemas import DataGrant
        user = get_ue(fields[0])
        if user is None:
            if not empty(fields[1:]):
                raise ValueError("data no-op fields must all be NOOP")
            return None
        return DataGrant(user, number(fields[1], "PRB"), number(fields[2], "LEN"),
                         number(fields[3], "MCS"), number(fields[4], "SYM"))

    pdsch = data(tokens[5:10])
    pusch = data(tokens[11:16])
    pucch_fields = tokens[17:19]
    pucch_ue = get_ue(pucch_fields[0])
    if pucch_ue is None:
        if pucch_fields[1] != "NOOP":
            raise ValueError("PUCCH no-op fields must all be NOOP")
        pucch = None
    else:
        from .schemas import PucchGrant
        pucch = PucchGrant(pucch_ue, number(pucch_fields[1], "PRB"))
    return Decision(pdcch, pdsch, pusch, pucch)


def _record(name: str, fields: list[list[str]]) -> list[str]:
    result = [name]
    for field in fields:
        result.extend(field)
    return result


def context_records(config: CellConfig, observation: Observation, state: SchedulerState) -> list[list[str]]:
    initial = _record("REC:IC", [
        _field("duplex", config.duplex), _field("dl_prbs", config.dl_prbs),
        _field("ul_prbs", config.ul_prbs), _field("cce_count", config.cce_count),
    ])
    ue_order = {ue.ue_id: index for index, ue in enumerate(sorted(config.ues, key=lambda item: item.ue_id))}
    live = [[f"K:slot", *offset_tokens(observation.slot, observation.slot)],
            _field("duplex", config.direction(observation.slot))]
    for ue in sorted(observation.ues, key=lambda item: item.ue_id):
        live += [_field("ue", f"UE{ue_order[ue.ue_id]}"), _field("priority", ue.priority),
                 _field("cqi", ue.cqi), _field("phr_db", ue.power_headroom_db),
                 _field("dl_bytes", ue.dl_buffer_bytes), _field("ul_bytes", ue.ul_buffer_bytes),
                 _field("pending_pucch", ue.pending_pucch)]
    records = [initial, _record("REC:OBS", live)]
    if len(state.history) != len(state.history_slots):
        raise ValueError("scheduler history decisions and slot indices must align")
    for previous, previous_slot in zip(state.history, state.history_slots):
        records.append(_record("REC:HISTORY", [[f"K:slot", *offset_tokens(previous_slot, observation.slot)],
                                               *_field("pdcch", previous.pdcch.ue_id if previous.pdcch else "NOOP"),
                                               *_field("pdsch", previous.pdsch.ue_id if previous.pdsch else "NOOP"),
                                               *_field("pusch", previous.pusch.ue_id if previous.pusch else "NOOP"),
                                               *_field("pucch", previous.pucch.ue_id if previous.pucch else "NOOP")]))
    return records


def build_context(config: CellConfig, observation: Observation, state: SchedulerState,
                  vocabulary: Vocabulary) -> list[int]:
    records = context_records(config, observation, state)
    limit = config.max_context_tokens
    mandatory = [records[0], records[1]]
    mandatory_length = sum(len(record) for record in mandatory)
    if mandatory_length > limit:
        raise ValueError(f"mandatory initial configuration and live observation need {mandatory_length} "
                         f"tokens, exceeding max_context_tokens={limit}")
    selected = mandatory[:]
    for record in reversed(records[2:]):
        if sum(map(len, selected)) + len(record) > limit:
            break
        selected.insert(1, record)
    return vocabulary.encode([token for record in selected for token in record])

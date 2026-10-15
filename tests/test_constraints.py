from ai_native_rrm.baseline import baseline_decision
from ai_native_rrm.constraints import validate_decision
from ai_native_rrm.context import action_tokens, parse_action
from ai_native_rrm.schemas import (
    CellConfig, DataGrant, Decision, Observation, PdcchGrant, PucchGrant, UEConfig,
)


def test_baseline_action_round_trip_and_pdcch_is_sequential():
    config = CellConfig(tuple(UEConfig(f"ue-{i}", priority=i) for i in range(4)))
    observation = Observation(0, tuple(
        UEConfig(ue.ue_id, priority=ue.priority, dl_buffer_bytes=200, ul_buffer_bytes=100)
        for ue in config.ues
    ))
    decision = baseline_decision(config, observation)
    tokens = action_tokens(decision, config)
    assert tokens[:4] == ["PDCCH", "UE3", "AGG4", "CCE0"]
    assert parse_action(tokens, config) == decision
    assert validate_decision(config, observation, decision).valid


def test_joint_validation_rejects_orphan_control_and_shared_ul_collision():
    config = CellConfig((UEConfig("u", dl_buffer_bytes=100, ul_buffer_bytes=100, pending_pucch=True),))
    ue = config.ues[0]
    observation = Observation(0, (ue,))
    orphan = Decision(pdcch=PdcchGrant("u", 4, 0))
    assert not validate_decision(config, observation, orphan).valid
    collision = Decision(
        pdcch=PdcchGrant("u", 4, 0),
        pdsch=DataGrant("u", 0, 1, 1, 14),
        pusch=DataGrant("u", 0, 1, 1, 14),
        pucch=PucchGrant("u", 0),
    )
    result = validate_decision(config, observation, collision)
    assert not result.valid
    assert "overlap" in result.reason


def test_pools_are_independent_and_tdd_direction_is_enforced():
    config = CellConfig((UEConfig("u", dl_buffer_bytes=100, ul_buffer_bytes=100),))
    observation = Observation(0, config.ues)
    simultaneous = Decision(PdcchGrant("u", 4, 0), DataGrant("u", 0, 1, 1, 14),
                            DataGrant("u", 0, 1, 1, 14))
    assert validate_decision(config, observation, simultaneous).valid
    tdd = CellConfig(config.ues, duplex="TDD", tdd_pattern=("DL",))
    assert "uplink is not available" in validate_decision(tdd, Observation(0, config.ues), simultaneous).reason


def test_exhaustion_invalid_bounds_empty_ues_and_noop():
    config = CellConfig((UEConfig("u", dl_buffer_bytes=100),), cce_count=1, dl_prbs=1)
    observation = Observation(0, config.ues)
    assert baseline_decision(config, observation).pdsch.prb_count == 1
    invalid = Decision(PdcchGrant("u", 4, 0), DataGrant("u", 0, 2, 1, 14))
    assert not validate_decision(config, observation, invalid).valid
    empty = CellConfig(())
    assert baseline_decision(empty, Observation(0, ())) == Decision()
    assert validate_decision(empty, Observation(0, ()), Decision()).valid

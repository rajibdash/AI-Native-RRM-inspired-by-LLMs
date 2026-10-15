from decimal import Decimal

import pytest

from ai_native_rrm.context import build_context
from ai_native_rrm.schemas import CellConfig, Decision, Observation, SchedulerState, UEConfig
from ai_native_rrm.tokenizer import (
    Vocabulary, float_from_tokens, float_tokens, integer_from_tokens, integer_tokens, offset_tokens,
)


def test_integer_and_float_token_round_trips_and_bounds():
    for value in (0, 7, 100, 12_345_678, -1, -999_999_999):
        assert integer_from_tokens(integer_tokens(value)) == value
    assert float_from_tokens(float_tokens(0)) == Decimal("0.000000")
    assert float_from_tokens(float_tokens(-12.345678)) == Decimal("-12.345678")
    assert float_from_tokens(float_tokens(1.23456789)) == Decimal("1.234568")
    with pytest.raises(ValueError):
        integer_tokens(1_000_000_000)
    with pytest.raises(ValueError):
        float_tokens(float("inf"))
    with pytest.raises(ValueError):
        float_tokens(1_000_000)


def test_offsets_are_signed_relative_and_vocabulary_is_fixed():
    assert integer_from_tokens(offset_tokens(8, 8)[1:]) == 0
    assert integer_from_tokens(offset_tokens(3, 8)[1:]) == -5
    assert integer_from_tokens(offset_tokens(10, 8)[1:]) == 2
    first, second = Vocabulary(), Vocabulary()
    assert first.state_dict() == second.state_dict()
    encoded = first.encode(["PDCCH", "UE0", "<EOS>"])
    assert first.decode(encoded) == ["PDCCH", "UE0", "<EOS>"]
    assert first.decode(first.encode(["not-in-vocabulary"])) == ["<UNK>"]
    assert Vocabulary.from_state_dict(first.state_dict()).state_dict() == first.state_dict()


def test_context_preserves_configuration_and_live_observation_before_history():
    config = CellConfig((UEConfig("z", dl_buffer_bytes=12, ul_buffer_bytes=2),),
                        max_context_tokens=130)
    observation = Observation(12, (UEConfig("z", dl_buffer_bytes=345, ul_buffer_bytes=67),))
    state = SchedulerState([Decision() for _ in range(10)], list(range(2, 12)))
    vocab = Vocabulary()
    tokens = vocab.decode(build_context(config, observation, state, vocab))
    assert tokens[0] == "REC:IC"
    assert "REC:OBS" in tokens
    assert tokens.index("REC:OBS") > max(i for i, token in enumerate(tokens) if token == "REC:HISTORY")
    assert tokens.count("REC:HISTORY") < len(state.history)
    assert "OFFSET" in tokens
    assert any(token == "D45" for token in tokens)


def test_mandatory_context_overflow_is_explicit():
    config = CellConfig((UEConfig("ue", dl_buffer_bytes=1),), max_context_tokens=8)
    with pytest.raises(ValueError, match="mandatory initial configuration and live observation"):
        build_context(config, Observation(0, config.ues), SchedulerState(), Vocabulary())

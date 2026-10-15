import torch
from torch import nn

from ai_native_rrm.agent import UnifiedAgent
from ai_native_rrm.baseline import baseline_decision
from ai_native_rrm.context import action_tokens
from ai_native_rrm.model import SharedTransformer
from ai_native_rrm.registry import TaskRegistry, TaskSpec
from ai_native_rrm.schemas import CellConfig, Decision, Observation, SchedulerState, UEConfig
from ai_native_rrm.simulator import default_config, run_episode
from ai_native_rrm.tokenizer import BOS, EOS, Vocabulary


def test_transformer_causal_mask_blocks_future_target_tokens():
    torch.manual_seed(3)
    vocab = Vocabulary()
    model = SharedTransformer(len(vocab.tokens), vocab.ids["<PAD>"], dimension=16, heads=4, layers=1)
    model.eval()
    source = torch.tensor([[vocab.ids["REC:IC"], vocab.ids["FDD"]]])
    first = torch.tensor([[vocab.ids[BOS], vocab.ids["PDCCH"], vocab.ids["UE0"]]])
    changed_future = torch.tensor([[vocab.ids[BOS], vocab.ids["PDCCH"], vocab.ids["UE7"]]])
    with torch.no_grad():
        a, b = model(source, first), model(source, changed_future)
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-6)


class StubModel(nn.Module):
    def __init__(self, vocabulary, output):
        super().__init__()
        self.embedding = nn.Embedding(len(vocabulary.tokens), 4)
        self.output = output

    def generate(self, source, bos_id, eos_id):
        return self.output


def test_untrained_model_uses_baseline_and_bad_learned_action_falls_back():
    config = CellConfig((UEConfig("ue-a", dl_buffer_bytes=100),))
    observation = Observation(0, config.ues)
    vocabulary = Vocabulary()
    untrained = UnifiedAgent(config, StubModel(vocabulary, []), vocabulary)
    assert untrained.decide(observation, SchedulerState()).status == "untrained"

    orphan = Decision()
    tokens = action_tokens(orphan, config)
    tokens[:4] = ["PDCCH", "UE0", "AGG4", "CCE0"]
    ids = vocabulary.encode(tokens + [EOS])
    model = StubModel(vocabulary, ids)
    agent = UnifiedAgent(config, model, vocabulary, trained=True)
    result = agent.decide(observation, SchedulerState())
    assert result.status == "fallback"
    assert result.decision == baseline_decision(config, observation)


def test_registered_task_validation_hook_participates_in_composed_plan():
    config = CellConfig((UEConfig("ue-a", dl_buffer_bytes=100),))
    observation = Observation(0, config.ues)
    vocabulary = Vocabulary()
    output = vocabulary.encode(action_tokens(baseline_decision(config, observation), config) + [EOS])
    registry = TaskRegistry()
    registry.register(TaskSpec("EXPERIMENTAL", "test extension", ("field",)),
                      validator=lambda _config, _observation, decision:
                      "deliberate rejection" if decision.pdsch else None)
    agent = UnifiedAgent(config, StubModel(vocabulary, output), vocabulary, trained=True, registry=registry)
    assert agent.decide(observation, SchedulerState()).status == "fallback"


def test_history_changes_only_when_applied_and_seeded_simulation_repeats():
    config = default_config()
    agent = UnifiedAgent(config)
    observation = Observation(0, tuple(
        UEConfig(ue.ue_id, ue.priority, 10, 5.0, 400, 400, True) for ue in config.ues
    ))
    state = SchedulerState()
    result = agent.decide(observation, state)
    assert state.history == []
    agent.record_applied(result, state, observation.slot)
    assert state.history == [result.decision]
    first = run_episode(config, UnifiedAgent(config), seed=9, slots=4)
    second = run_episode(config, UnifiedAgent(config), seed=9, slots=4)
    assert first == second
    assert all(item.feasible for item in first)

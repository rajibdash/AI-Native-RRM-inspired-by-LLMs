from __future__ import annotations

from dataclasses import dataclass
from dataclasses import asdict

import torch

from .baseline import baseline_decision
from .constraints import validate_decision
from .context import action_tokens, build_context, parse_action
from .model import SharedTransformer
from .schemas import CellConfig, Decision, Observation, SchedulerState
from .registry import TaskRegistry
from .tokenizer import BOS, EOS, Vocabulary


@dataclass(frozen=True)
class AgentResult:
    decision: Decision
    status: str
    reason: str
    raw_tokens: tuple[str, ...] = ()


class UnifiedAgent:
    def __init__(self, config: CellConfig, model: SharedTransformer | None = None,
                 vocabulary: Vocabulary | None = None, device: str = "cpu",
                 trained: bool = False, checkpoint_config: dict | None = None,
                 registry: TaskRegistry | None = None) -> None:
        self.config = config
        self.model = model
        self.trained = trained
        self.registry = registry or TaskRegistry()
        if checkpoint_config is not None:
            expected = dict(checkpoint_config)
            expected["ues"] = tuple(dict(ue) for ue in expected["ues"])
            if asdict(config) != expected:
                raise ValueError("checkpoint cell configuration does not match the agent configuration")
        self.vocabulary = vocabulary or Vocabulary()
        self.device = torch.device(device)
        if model is not None:
            model.to(self.device).eval()
            if model.embedding.num_embeddings != len(self.vocabulary.tokens):
                raise ValueError("model and vocabulary sizes do not match")
            position = getattr(model, "position", None)
            if position is not None and config.max_context_tokens > position.encoding.shape[1]:
                raise ValueError("cell context limit exceeds the model positional encoding capacity")

    def decide(self, observation: Observation, state: SchedulerState) -> AgentResult:
        if self.model is None or not self.trained:
            decision = baseline_decision(self.config, observation)
            status = "baseline" if self.model is None else "untrained"
            reason = "deterministic reference scheduler" if self.model is None else \
                "model is untrained; deterministic reference scheduler used"
            extension_reason = self.registry.validate_extensions(self.config, observation, decision)
            if extension_reason:
                decision = Decision()
                reason = f"{reason}; no-op because {extension_reason}"
            return AgentResult(decision, status, reason)
        source_ids = build_context(self.config, observation, state, self.vocabulary)
        source = torch.tensor([source_ids], dtype=torch.long, device=self.device)
        generated = self.model.generate(source, self.vocabulary.ids[BOS], self.vocabulary.ids[EOS])
        tokens = self.vocabulary.decode(generated)
        if EOS not in tokens:
            return self._fallback(observation, "model output did not terminate", tokens)
        tokens = tokens[:tokens.index(EOS)]
        try:
            decision = parse_action(tokens, self.config)
        except ValueError as error:
            return self._fallback(observation, str(error), tokens)
        validation = validate_decision(self.config, observation, decision)
        if not validation.valid:
            return self._fallback(observation, validation.reason, tokens)
        extension_reason = self.registry.validate_extensions(self.config, observation, decision)
        if extension_reason:
            return self._fallback(observation, extension_reason, tokens)
        return AgentResult(decision, "learned", "model action passed whole-slot validation", tuple(tokens))

    def _fallback(self, observation: Observation, reason: str, tokens: list[str]) -> AgentResult:
        fallback = baseline_decision(self.config, observation)
        extension_reason = self.registry.validate_extensions(self.config, observation, fallback)
        if extension_reason:
            fallback = Decision()
            reason = f"{reason}; baseline rejected: {extension_reason}"
        return AgentResult(fallback, "fallback", f"rejected model action: {reason}", tuple(tokens))

    def record_applied(self, result: AgentResult, state: SchedulerState, slot: int) -> None:
        if result.status in {"baseline", "untrained", "learned", "fallback"}:
            state.history.append(result.decision)
            state.history_slots.append(slot)
            del state.history[:-8]
            del state.history_slots[:-8]


def decision_tokens(result: AgentResult, config: CellConfig) -> tuple[str, ...]:
    return tuple(action_tokens(result.decision, config))

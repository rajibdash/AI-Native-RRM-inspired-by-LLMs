from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from .agent import UnifiedAgent
from .baseline import baseline_decision
from .context import action_tokens, build_context
from .model import SharedTransformer, shifted_targets
from .schemas import CellConfig, SchedulerState, UEConfig
from .simulator import SyntheticCell, default_config, run_episode
from .tokenizer import BOS, EOS, Vocabulary


def collect_examples(episodes: int, seed_start: int = 0, slots: int = 8, traffic_bytes: int = 1200):
    config = default_config()
    examples = []
    for seed in range(seed_start, seed_start + episodes):
        cell = SyntheticCell(config, seed, traffic_bytes)
        state = SchedulerState()
        for _ in range(slots):
            observation = cell.observation()
            decision = baseline_decision(config, observation)
            examples.append((build_context(config, observation, state, Vocabulary()),
                             Vocabulary().encode(action_tokens(decision, config))))
            cell.apply(observation, decision)
            state.history.append(decision)
            state.history_slots.append(observation.slot)
            del state.history[:-8]
            del state.history_slots[:-8]
    return config, examples


def episode_seed_splits(episodes: int) -> dict[str, range]:
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    validation = max(2, episodes // 3)
    test = max(2, episodes // 3)
    return {
        "train": range(0, episodes),
        "validation": range(10_000, 10_000 + validation),
        "test": range(20_000, 20_000 + test),
    }


def _batch(examples, indices, pad_id, bos_id):
    source_len = max(len(examples[i][0]) for i in indices)
    target_len = max(len(examples[i][1]) + 1 for i in indices)
    source = torch.full((len(indices), source_len), pad_id, dtype=torch.long)
    targets = torch.full((len(indices), target_len), pad_id, dtype=torch.long)
    for row, index in enumerate(indices):
        src, target = examples[index]
        source[row, :len(src)] = torch.tensor(src)
        targets[row, :len(target)] = torch.tensor(target)
        targets[row, len(target)] = Vocabulary().ids[EOS]
    decoder_input, labels = shifted_targets(targets, bos_id)
    return source, decoder_input, labels


def train_checkpoint(output: str | Path, episodes: int = 8, slots: int = 6,
                     epochs: int = 8, seed: int = 7, dimension: int = 32) -> dict:
    if episodes < 1 or slots < 1 or epochs < 1:
        raise ValueError("episodes, slots, and epochs must be positive")
    if dimension < 4 or dimension % 4:
        raise ValueError("model dimension must be a positive multiple of 4")
    torch.manual_seed(seed)
    random.seed(seed)
    vocabulary = Vocabulary()
    splits = episode_seed_splits(episodes)
    config, train_data = collect_examples(episodes, splits["train"].start, slots)
    _, validation_data = collect_examples(len(splits["validation"]), splits["validation"].start, slots)
    model = SharedTransformer(len(vocabulary.tokens), vocabulary.ids["<PAD>"], dimension=dimension,
                              maximum_length=max(config.max_context_tokens, 64))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss(ignore_index=vocabulary.ids["<PAD>"])
    for _ in range(epochs):
        model.train()
        order = list(range(len(train_data)))
        random.shuffle(order)
        for start in range(0, len(order), 8):
            source, decoder, labels = _batch(train_data, order[start:start + 8],
                                             vocabulary.ids["<PAD>"], vocabulary.ids[BOS])
            optimizer.zero_grad()
            logits = model(source, decoder)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    validation = evaluate_teacher_forced(model, validation_data, vocabulary)
    checkpoint = {
        "format": 1, "tokenizer_version": 1, "vocabulary": vocabulary.state_dict(),
        "prototype_config": asdict(config), "normalization": None, "config": {
            "dimension": dimension, "heads": 4, "layers": 1,
            "maximum_length": max(config.max_context_tokens, 64),
        }, "model": model.state_dict(), "validation": validation,
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return {"checkpoint": str(path), "training_examples": len(train_data),
            "validation_examples": len(validation_data), "validation": validation}


def evaluate_teacher_forced(model, examples, vocabulary):
    model.eval()
    correct = total = exact = 0
    actions = 0
    field_correct: dict[str, int] = {}
    field_total: dict[str, int] = {}
    fields = {
        "pdcch_ue": 1, "pdcch_aggregation": 2, "pdcch_start_cce": 3,
        "pdsch_ue": 5, "pdsch_start_prb": 6, "pdsch_prb_count": 7,
        "pdsch_mcs": 8, "pdsch_symbols": 9, "pusch_ue": 11,
        "pusch_start_prb": 12, "pusch_prb_count": 13, "pusch_mcs": 14,
        "pusch_symbols": 15, "pucch_ue": 17, "pucch_prb": 18,
    }
    with torch.no_grad():
        for start in range(0, len(examples), 8):
            indices = list(range(start, min(start + 8, len(examples))))
            source, decoder, labels = _batch(examples, indices, vocabulary.ids["<PAD>"], vocabulary.ids[BOS])
            predictions = model(source, decoder).argmax(-1)
            mask = labels.ne(vocabulary.ids["<PAD>"])
            correct += int((predictions.eq(labels) & mask).sum())
            total += int(mask.sum())
            for row in range(len(indices)):
                length = int(mask[row].sum())
                exact += int(torch.equal(predictions[row, :length], labels[row, :length]))
                actions += 1
                for name, position in fields.items():
                    field_correct[name] = field_correct.get(name, 0) + int(
                        predictions[row, position].eq(labels[row, position]))
                    field_total[name] = field_total.get(name, 0) + 1
    return {
        "teacher_forced_token_accuracy": correct / max(total, 1),
        "teacher_forced_exact_action_accuracy": exact / max(actions, 1),
        "teacher_forced_field_accuracy": {
            name: field_correct[name] / field_total[name] for name in fields
        },
    }


def load_checkpoint(path: str | Path, device: str = "cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format") != 1 or checkpoint.get("tokenizer_version") != 1:
        raise ValueError("unsupported checkpoint format")
    vocabulary = Vocabulary.from_state_dict(checkpoint["vocabulary"])
    saved_cell = checkpoint.get("prototype_config")
    if not isinstance(saved_cell, dict) or checkpoint.get("normalization") is not None:
        raise ValueError("checkpoint is missing compatible prototype configuration")
    cell_config = dict(saved_cell)
    cell_config["ues"] = tuple(UEConfig(**ue) for ue in saved_cell["ues"])
    CellConfig(**cell_config)
    config = checkpoint["config"]
    model = SharedTransformer(len(vocabulary.tokens), vocabulary.ids["<PAD>"],
                              dimension=config["dimension"], heads=config["heads"],
                              layers=config["layers"], maximum_length=config["maximum_length"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, vocabulary, checkpoint


def evaluate_closed_loop(model, vocabulary, episodes: int = 4, slots: int = 6,
                         seed_start: int = 20_000, checkpoint_config: dict | None = None):
    if episodes < 1 or slots < 1:
        raise ValueError("episodes and slots must be positive")
    config = default_config()
    agent = UnifiedAgent(config, model, vocabulary, trained=True, checkpoint_config=checkpoint_config)
    all_results = []
    started = perf_counter()
    for seed in range(seed_start, seed_start + episodes):
        all_results.extend(run_episode(config, agent, seed, slots))
    learned = sum(r.policy_status == "learned" for r in all_results)
    fallbacks = sum(r.policy_status == "fallback" for r in all_results)
    elapsed = perf_counter() - started
    per_ue = {ue.ue_id: 0 for ue in config.ues}
    for result in all_results:
        if result.decision.pdsch:
            per_ue[result.decision.pdsch.ue_id] += result.dl_served_bytes
        if result.decision.pusch:
            per_ue[result.decision.pusch.ue_id] += result.ul_served_bytes
    served = list(per_ue.values())
    fairness = (sum(served) ** 2 / (len(served) * sum(value * value for value in served))) \
        if served and sum(value * value for value in served) else 0.0
    return {
        "episodes": episodes, "slots": len(all_results),
        "feasible_before_fallback_rate": learned / max(len(all_results), 1),
        "fallback_rate": fallbacks / max(len(all_results), 1),
        "dl_bytes_served": sum(r.dl_served_bytes for r in all_results),
        "ul_bytes_served": sum(r.ul_served_bytes for r in all_results),
        "slots_with_any_grant": sum(bool(r.decision.pdsch or r.decision.pusch or r.decision.pucch) for r in all_results),
        "no_op_rate": sum(not (r.decision.pdsch or r.decision.pusch or r.decision.pucch)
                          for r in all_results) / max(len(all_results), 1),
        "jain_service_fairness": fairness,
        "runtime_seconds": elapsed,
        "note": "Synthetic teacher-imitation closed-loop evaluation; not real-radio performance or optimality.",
    }


def write_jsonl(path: str | Path, episodes: int, slots: int, seed_start: int = 0) -> int:
    config, examples = collect_examples(episodes, seed_start, slots)
    vocabulary = Vocabulary()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for source, target in examples:
            output.write(json.dumps({"source": vocabulary.decode(source), "target": vocabulary.decode(target)}) + "\n")
    return len(examples)

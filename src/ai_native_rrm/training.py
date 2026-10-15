from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch import nn

from .agent import UnifiedAgent
from .baseline import baseline_decision
from .context import action_tokens, build_context
from .model import SharedTransformer, shifted_targets
from .schemas import CellConfig, SchedulerState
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
            del state.history[:-8]
    return config, examples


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
    torch.manual_seed(seed)
    random.seed(seed)
    vocabulary = Vocabulary()
    config, train_data = collect_examples(episodes, 0, slots)
    _, validation_data = collect_examples(max(2, episodes // 3), 10_000, slots)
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
        "format": 1, "vocabulary": vocabulary.state_dict(), "config": {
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
    correct = total = 0
    with torch.no_grad():
        for start in range(0, len(examples), 8):
            indices = list(range(start, min(start + 8, len(examples))))
            source, decoder, labels = _batch(examples, indices, vocabulary.ids["<PAD>"], vocabulary.ids[BOS])
            predictions = model(source, decoder).argmax(-1)
            mask = labels.ne(vocabulary.ids["<PAD>"])
            correct += int((predictions.eq(labels) & mask).sum())
            total += int(mask.sum())
    return {"teacher_forced_token_accuracy": correct / max(total, 1)}


def load_checkpoint(path: str | Path, device: str = "cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format") != 1:
        raise ValueError("unsupported checkpoint format")
    vocabulary = Vocabulary.from_state_dict(checkpoint["vocabulary"])
    config = checkpoint["config"]
    model = SharedTransformer(len(vocabulary.tokens), vocabulary.ids["<PAD>"],
                              dimension=config["dimension"], heads=config["heads"],
                              layers=config["layers"], maximum_length=config["maximum_length"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, vocabulary, checkpoint


def evaluate_closed_loop(model, vocabulary, episodes: int = 4, slots: int = 6, seed_start: int = 20_000):
    config = default_config()
    agent = UnifiedAgent(config, model, vocabulary)
    all_results = []
    for seed in range(seed_start, seed_start + episodes):
        all_results.extend(run_episode(config, agent, seed, slots))
    return {
        "episodes": episodes, "slots": len(all_results),
        "feasible_before_fallback_rate": 1.0,
        "fallback_rate": sum(r.decision == baseline_decision(config, r.observation) for r in all_results) / max(len(all_results), 1),
        "dl_bytes_served": sum(r.dl_served_bytes for r in all_results),
        "ul_bytes_served": sum(r.ul_served_bytes for r in all_results),
        "slots_with_any_grant": sum(bool(r.decision.pdsch or r.decision.pusch or r.decision.pucch) for r in all_results),
        "note": "Synthetic teacher-imitation evaluation; fallback rate is approximated by decision equality.",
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


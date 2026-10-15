import json

import pytest
import torch

from ai_native_rrm.training import (
    _batch, episode_seed_splits, evaluate_closed_loop, load_checkpoint, train_checkpoint,
)
from ai_native_rrm.agent import UnifiedAgent
from ai_native_rrm.schemas import CellConfig
from ai_native_rrm.tokenizer import BOS, Vocabulary


def test_seed_splits_do_not_overlap_and_batches_shift_and_mask_padding():
    splits = episode_seed_splits(4)
    assert not (set(splits["train"]) & set(splits["validation"]))
    assert not (set(splits["train"]) & set(splits["test"]))
    assert not (set(splits["validation"]) & set(splits["test"]))
    vocabulary = Vocabulary()
    examples = [([10, 11], [20]), ([10, 11, 12], [21, 22])]
    source, decoder, labels = _batch(examples, [0, 1], vocabulary.ids["<PAD>"], vocabulary.ids[BOS])
    assert source.shape == (2, 3)
    assert decoder[0, 0].item() == vocabulary.ids[BOS]
    assert labels[0, 1].item() == vocabulary.ids["<EOS>"]
    assert labels[0, 2].item() == vocabulary.ids["<PAD>"]


def test_tiny_train_checkpoint_reload_and_closed_loop(tmp_path):
    torch.set_num_threads(1)
    checkpoint = tmp_path / "tiny.pt"
    result = train_checkpoint(checkpoint, episodes=1, slots=2, epochs=1, seed=11, dimension=16)
    assert result["training_examples"] == 2
    model, vocabulary, metadata = load_checkpoint(checkpoint)
    assert metadata["tokenizer_version"] == 1
    assert len(vocabulary.tokens) == model.embedding.num_embeddings
    assert "teacher_forced_exact_action_accuracy" in metadata["validation"]
    with pytest.raises(ValueError, match="does not match"):
        UnifiedAgent(CellConfig((), dl_prbs=12), model, vocabulary, trained=True,
                     checkpoint_config=metadata["prototype_config"])
    metrics = evaluate_closed_loop(model, vocabulary, episodes=1, slots=2)
    assert metrics["slots"] == 2
    assert 0 <= metrics["feasible_before_fallback_rate"] <= 1
    assert 0 <= metrics["fallback_rate"] <= 1

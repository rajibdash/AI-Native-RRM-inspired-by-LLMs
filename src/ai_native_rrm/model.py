from __future__ import annotations

import torch
from torch import nn

from .tokenizer import BOS, EOS, PAD


class PositionalEncoding(nn.Module):
    def __init__(self, dimension: int, maximum: int = 512) -> None:
        super().__init__()
        positions = torch.arange(maximum).unsqueeze(1)
        scale = torch.exp(torch.arange(0, dimension, 2) * (-torch.log(torch.tensor(10000.0)) / dimension))
        encoding = torch.zeros(maximum, dimension)
        encoding[:, 0::2] = torch.sin(positions * scale)
        encoding[:, 1::2] = torch.cos(positions * scale[:encoding[:, 1::2].shape[1]])
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[1] > self.encoding.shape[1]:
            raise ValueError("sequence exceeds model positional encoding capacity")
        return values + self.encoding[:, :values.shape[1]]


class SharedTransformer(nn.Module):
    """Task-conditioned shared encoder/decoder; actions are autoregressive token sequences."""

    def __init__(self, vocabulary_size: int, pad_id: int, dimension: int = 32, heads: int = 4,
                 layers: int = 1, maximum_length: int = 256) -> None:
        super().__init__()
        if dimension % heads:
            raise ValueError("model dimension must be divisible by attention heads")
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocabulary_size, dimension, padding_idx=pad_id)
        self.position = PositionalEncoding(dimension, maximum_length)
        self.transformer = nn.Transformer(
            dimension, heads, num_encoder_layers=layers, num_decoder_layers=layers,
            dim_feedforward=dimension * 2, dropout=0.0, batch_first=True,
        )
        self.output = nn.Linear(dimension, vocabulary_size)

    def forward(self, source: torch.Tensor, target_input: torch.Tensor) -> torch.Tensor:
        source_padding = source.eq(self.pad_id)
        target_padding = target_input.eq(self.pad_id)
        target_length = target_input.shape[1]
        causal = torch.triu(torch.ones((target_length, target_length), device=source.device, dtype=torch.bool), 1)
        src = self.position(self.embedding(source))
        tgt = self.position(self.embedding(target_input))
        hidden = self.transformer(
            src, tgt, tgt_mask=causal, src_key_padding_mask=source_padding,
            tgt_key_padding_mask=target_padding, memory_key_padding_mask=source_padding,
        )
        return self.output(hidden)

    @torch.no_grad()
    def generate(self, source: torch.Tensor, bos_id: int, eos_id: int, maximum: int = 24) -> list[int]:
        self.eval()
        target = torch.tensor([[bos_id]], device=source.device)
        for _ in range(maximum):
            logits = self(source, target)[:, -1]
            next_id = int(logits.argmax(dim=-1).item())
            if next_id in {self.pad_id, bos_id}:
                next_id = eos_id
            target = torch.cat((target, torch.tensor([[next_id]], device=source.device)), dim=1)
            if next_id == eos_id:
                break
        return target[0, 1:].tolist()


def shifted_targets(targets: torch.Tensor, bos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    decoder_input = torch.full_like(targets, PAD_ID_PLACEHOLDER)
    decoder_input[:, 0] = bos_id
    decoder_input[:, 1:] = targets[:, :-1]
    return decoder_input, targets


PAD_ID_PLACEHOLDER = 0


"""~5.3M-parameter (5,322,240) causal Transformer LM."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from gutenberg_experiment.constants import MAX_SEQ_LEN, TARGET_PARAM_COUNT, VOCAB_SIZE


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    max_seq_len: int = MAX_SEQ_LEN
    dropout: float = 0.1


class CausalTransformerLM(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max {self.cfg.max_seq_len}")
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, -1)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        mask = self.causal_mask[:t, :t]
        x = self.blocks(x, mask=mask)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def default_config_for_budget() -> TransformerConfig:
    cfg = TransformerConfig()
    model = CausalTransformerLM(cfg)
    n = model.count_parameters()
    # Adjust layers slightly if far from target.
    if n < TARGET_PARAM_COUNT * 0.85:
        cfg = TransformerConfig(n_layers=5)
        model = CausalTransformerLM(cfg)
        n = model.count_parameters()
    if n > TARGET_PARAM_COUNT * 1.15:
        cfg = TransformerConfig(n_layers=3)
    return cfg


def cross_entropy_nats(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Mean CE in nats per token."""
    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )
"""Streaming token chunks for LM training."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch.utils.data import IterableDataset

from gutenberg_experiment.constants import MAX_SEQ_LEN


@dataclass
class LMBatch:
    input_ids: torch.Tensor
    labels: torch.Tensor


def encode_corpus(tokenizer, texts: list[str]) -> list[int]:
    ids: list[int] = []
    for text in texts:
        ids.extend(tokenizer.encode(text, add_special_tokens=False).ids)
        eos = tokenizer.token_to_id("[EOS]")
        if eos is not None:
            ids.append(eos)
    return ids


class TokenChunkIter(IterableDataset):
    def __init__(self, token_ids: list[int], seq_len: int = MAX_SEQ_LEN):
        self.token_ids = token_ids
        self.seq_len = seq_len

    def __iter__(self):
        i = 0
        n = len(self.token_ids)
        while i + self.seq_len + 1 <= n:
            chunk = self.token_ids[i : i + self.seq_len + 1]
            inp = torch.tensor(chunk[:-1], dtype=torch.long)
            lab = torch.tensor(chunk[1:], dtype=torch.long)
            yield inp, lab
            i += self.seq_len


def infinite_batches(
    token_ids: list[int],
    *,
    batch_size: int,
    seq_len: int = MAX_SEQ_LEN,
    seed: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    rng = random.Random(seed)
    positions = list(range(0, max(len(token_ids) - seq_len - 1, 1), seq_len))
    while True:
        rng.shuffle(positions)
        batch_inp: list[torch.Tensor] = []
        batch_lab: list[torch.Tensor] = []
        for pos in positions:
            chunk = token_ids[pos : pos + seq_len + 1]
            if len(chunk) < seq_len + 1:
                continue
            batch_inp.append(torch.tensor(chunk[:-1], dtype=torch.long))
            batch_lab.append(torch.tensor(chunk[1:], dtype=torch.long))
            if len(batch_inp) == batch_size:
                yield torch.stack(batch_inp), torch.stack(batch_lab)
                batch_inp, batch_lab = [], []
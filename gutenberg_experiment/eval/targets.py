"""Shared next-token targets for matched model scoring."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ScoringTargets:
    """Flattened next-token prediction pairs for one book."""

    input_ids: torch.Tensor  # shape [N, max_len]
    target_ids: torch.Tensor  # shape [N, max_len] with -100 mask positions
    book_id: int

    def num_scored_tokens(self) -> int:
        return int((self.target_ids != -100).sum().item())


def tokenize_book(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False).ids


def build_scoring_windows(
    token_ids: list[int],
    *,
    book_id: int,
    max_len: int,
) -> ScoringTargets:
    """Non-overlapping causal windows; last token in each position is the target."""
    if len(token_ids) < 2:
        raise ValueError("book too short to score")
    # Pad to full windows for efficient batching.
    usable = (len(token_ids) // max_len) * max_len
    if usable < max_len:
        usable = max_len
    chunk = token_ids[:usable]
    rows = []
    for start in range(0, usable, max_len):
        rows.append(chunk[start : start + max_len])
    input_ids = torch.tensor(rows, dtype=torch.long)
    target_ids = input_ids.clone()
    # Predict next token: shift within each row; mask last column.
    target_ids[:, :-1] = input_ids[:, 1:]
    target_ids[:, -1] = -100
    return ScoringTargets(input_ids=input_ids, target_ids=target_ids, book_id=book_id)


def collect_test_targets(
    tokenizer,
    test_books: list[tuple[int, str]],
    *,
    max_len: int,
) -> list[ScoringTargets]:
    out: list[ScoringTargets] = []
    for gid, text in test_books:
        ids = tokenize_book(tokenizer, text)
        out.append(build_scoring_windows(ids, book_id=gid, max_len=max_len))
    return out


def assert_identical_target_tensors(a: ScoringTargets, b: ScoringTargets) -> None:
    if a.book_id != b.book_id:
        raise AssertionError("book_id mismatch")
    if not torch.equal(a.target_ids, b.target_ids):
        raise AssertionError("target_ids differ between scoring paths")
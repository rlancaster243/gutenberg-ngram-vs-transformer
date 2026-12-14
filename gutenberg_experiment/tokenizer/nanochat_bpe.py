"""BPE tokenizer for the nanochat arm (train split only, HF tokenizers backend)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from gutenberg_experiment.constants import ARTIFACTS_DIR, VOCAB_SIZE
from gutenberg_experiment.data.corpus import texts_for_split
from gutenberg_experiment.data.manifest import CorpusManifest
from gutenberg_experiment.eval.bpb import token_bytes_table_huggingface


NANOCHAT_TOKENIZER_DIR = ARTIFACTS_DIR / "nanochat_tokenizer"
NANOCHAT_TOKENIZER_PATH = NANOCHAT_TOKENIZER_DIR / "tokenizer.json"


def train_nanochat_bpe(
    manifest: CorpusManifest,
    *,
    fixture_dir: Path | None = None,
    vocab_size: int = VOCAB_SIZE,
    out_dir: Path | None = None,
    train_texts: list[str] | None = None,
) -> tuple[Tokenizer, str]:
    out_dir = out_dir or NANOCHAT_TOKENIZER_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if train_texts is None:
        train_texts = [t for _, t in texts_for_split(manifest, "train", fixture_dir=fixture_dir)]
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|bos|>"],
        show_progress=False,
    )
    tokenizer.train_from_iterator(train_texts, trainer=trainer)
    out_path = out_dir / "tokenizer.json"
    tokenizer.save(str(out_path))
    tok_hash = hashlib.sha256(out_path.read_bytes()).hexdigest()
    meta = {"vocab_size": vocab_size, "sha256": tok_hash}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return tokenizer, tok_hash


def load_nanochat_bpe(path: Path | None = None) -> Tokenizer:
    path = path or NANOCHAT_TOKENIZER_PATH
    return Tokenizer.from_file(str(path))


def encode_text(tokenizer: Tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False).ids


def encode_corpus_nanochat(tokenizer: Tokenizer, texts: list[str]) -> list[int]:
    ids: list[int] = []
    bos = tokenizer.token_to_id("<|bos|>")
    for text in texts:
        ids.extend(encode_text(tokenizer, text))
        if bos is not None:
            ids.append(bos)
    return ids


def nanochat_token_bytes(tokenizer: Tokenizer, vocab_size: int = VOCAB_SIZE):
    import torch

    bos_id = tokenizer.token_to_id("<|bos|>")
    special = {bos_id} if bos_id is not None else set()

    def decode_bytes(tok_id: int) -> bytes:
        if tok_id in special:
            return b""
        return tokenizer.decode([tok_id]).encode("utf-8")

    from gutenberg_experiment.eval.bpb import token_bytes_table_from_decoder

    return token_bytes_table_from_decoder(vocab_size, decode_bytes, special_ids=special)
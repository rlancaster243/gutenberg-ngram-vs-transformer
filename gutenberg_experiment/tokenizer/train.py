"""Train a small BPE tokenizer on training-split books only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from gutenberg_experiment.constants import ARTIFACTS_DIR, VOCAB_SIZE
from gutenberg_experiment.data.manifest import CorpusManifest
from gutenberg_experiment.data.corpus import texts_for_split


def train_tokenizer(
    manifest: CorpusManifest,
    *,
    fixture_dir: Path | None = None,
    vocab_size: int = VOCAB_SIZE,
    out_dir: Path | None = None,
) -> tuple[Tokenizer, str]:
    train_pairs = texts_for_split(manifest, "train", fixture_dir=fixture_dir)
    if not train_pairs:
        raise ValueError("No training texts")
    out_dir = out_dir or (ARTIFACTS_DIR / "tokenizer")
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_file = out_dir / "train_corpus.txt"
    with corpus_file.open("w", encoding="utf-8") as f:
        for _, text in train_pairs:
            f.write(text)
            f.write("\n\n")

    unk = "[UNK]"
    eos = "[EOS]"
    tokenizer = Tokenizer(models.BPE(unk_token=unk))
    tokenizer.normalizer = normalizers.NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[unk, eos],
        min_frequency=2,
    )
    tokenizer.train([str(corpus_file)], trainer)
    tok_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tok_path))
    tok_hash = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    meta = {"vocab_size": vocab_size, "sha256": tok_hash}
    (out_dir / "tokenizer_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return tokenizer, tok_hash


def load_tokenizer(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def round_trip_check(tokenizer: Tokenizer, text: str) -> None:
    import unicodedata

    normalized = unicodedata.normalize("NFKC", text)
    ids = tokenizer.encode(normalized, add_special_tokens=False).ids
    decoded = tokenizer.decode(ids)
    if decoded != normalized:
        raise ValueError(
            "Tokenizer round-trip failed: "
            f"len(normalized)={len(normalized)} len(decoded)={len(decoded)}"
        )
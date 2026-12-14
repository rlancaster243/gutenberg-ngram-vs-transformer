import torch

from gutenberg_experiment.eval.score import score_ngram_on_targets, score_transformer_batched
from gutenberg_experiment.eval.targets import assert_identical_target_tensors, build_scoring_windows
from gutenberg_experiment.models.ngram import SmoothedNGram
from gutenberg_experiment.models.transformer import CausalTransformerLM, TransformerConfig


def test_scoring_paths_share_targets():
    ids = list(range(300))
    tgt_a = build_scoring_windows(ids, book_id=42, max_len=64)
    tgt_b = build_scoring_windows(ids, book_id=42, max_len=64)
    assert_identical_target_tensors(tgt_a, tgt_b)

    cfg = TransformerConfig(vocab_size=400, d_model=32, n_heads=2, n_layers=1, d_ff=64, max_seq_len=64)
    model = CausalTransformerLM(cfg)
    model.eval()
    device = torch.device("cpu")
    ngram = SmoothedNGram(order=3)
    ngram.fit(ids)
    assert tgt_a.target_ids is not tgt_b.target_ids
    assert torch.equal(tgt_a.target_ids, tgt_b.target_ids)
    score_transformer_batched(model, tgt_a, device)
    score_ngram_on_targets(ngram, tgt_a)
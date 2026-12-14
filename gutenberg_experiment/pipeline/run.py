"""Full experiment orchestration."""

from __future__ import annotations

import gc
import hashlib
import time
from pathlib import Path

from gutenberg_experiment.constants import ARTIFACTS_DIR, MANIFEST_PATH, MAX_SEQ_LEN
from gutenberg_experiment.data.corpus import texts_for_split
from gutenberg_experiment.data.manifest import CorpusManifest, build_manifest, load_catalog
from gutenberg_experiment.eval.bpb import token_bytes_table_huggingface
from gutenberg_experiment.eval.outcome import finalize_pass_bar
from gutenberg_experiment.eval.score import (
    BookScore,
    evaluate_pass_bar,
    mean_unweighted,
    score_book_with_optional_models,
    score_ngram_on_targets,
    score_transformer_batched,
)
from gutenberg_experiment.eval.targets import build_scoring_windows, tokenize_book
from gutenberg_experiment.models.ngram import fit_tune_with_peak_rss
from gutenberg_experiment.pipeline.arms import parse_arms
from gutenberg_experiment.pipeline.cuda_preflight import maybe_run_cuda_preflight
from gutenberg_experiment.pipeline.device import select_torch_device
from gutenberg_experiment.pipeline.gcs_upload import upload_gcs_results
from gutenberg_experiment.pipeline.progress import ProgressTracker, install_signal_handlers
from gutenberg_experiment.pipeline.receipt import RunReceipt, collect_runtime_info, hardware_description
from gutenberg_experiment.tokenizer.train import load_tokenizer, round_trip_check, train_tokenizer
from gutenberg_experiment.training.dataset import encode_corpus
from gutenberg_experiment.util.memory import peak_rss_mib
from gutenberg_experiment.training.train_transformer import train_transformer

NGRAM_ORDERS = [3, 4, 5, 6, 7]


def verify_manifest_sha256(manifest_path: Path, expected: str | None) -> None:
    if expected is None:
        return
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if digest != expected.lower():
        raise ValueError(
            f"Manifest sha256 mismatch for {manifest_path}: expected {expected}, got {digest}"
        )


def ensure_manifest(
    *,
    manifest_path: Path,
    catalog_path: Path,
    rebuild: bool,
    fixture_dir: Path | None,
    use_network: bool,
    expected_sha256: str | None = None,
) -> CorpusManifest:
    if rebuild or not manifest_path.exists():
        if expected_sha256:
            raise ValueError("Cannot rebuild manifest when --expected-manifest-sha256 is set")
        if fixture_dir:
            text_by_id: dict[int, str] = {}
            for b in load_catalog(catalog_path):
                gid = int(b["gutenberg_id"])
                p = fixture_dir / f"{gid}.txt"
                if not p.exists():
                    raise FileNotFoundError(f"Missing fixture for gutenberg_id={gid}: {p}")
                text_by_id[gid] = p.read_text(encoding="utf-8")
            return build_manifest(
                catalog_path=catalog_path,
                out_path=manifest_path,
                use_network=False,
                text_by_id=text_by_id,
            )
        return build_manifest(catalog_path=catalog_path, out_path=manifest_path, use_network=use_network)

    verify_manifest_sha256(manifest_path, expected_sha256)
    manifest = CorpusManifest.load(manifest_path)
    if fixture_dir is None and use_network:
        from gutenberg_experiment.data.corpus import fetch_cleaned_text

        for entry in manifest.books[:2]:
            fetch_cleaned_text(entry)
    return manifest


def run_experiment(
    *,
    seed: int = 42,
    rebuild_manifest: bool = False,
    catalog_path: Path | None = None,
    manifest_path: Path | None = None,
    fixture_dir: Path | None = None,
    use_network: bool = True,
    receipt_path: Path | None = None,
    mode: str = "full",
    enable_progress: bool = True,
    arms: str = "all",
    expected_manifest_sha256: str | None = None,
    device: str | None = None,
) -> RunReceipt:
    from gutenberg_experiment.constants import CATALOG_PATH

    catalog_path = catalog_path or CATALOG_PATH
    manifest_path = manifest_path or MANIFEST_PATH
    arm_set = parse_arms(arms)
    use_nanochat = "nanochat" in arm_set
    need_v1_encodings = "transformer" in arm_set or "ngram" in arm_set
    torch_device = select_torch_device(cli_device=device)
    hw = hardware_description(torch_device)
    runtime_info = collect_runtime_info(torch_device)
    print(f"DEVICE={torch_device.type} hardware={hw}", flush=True)
    started = time.monotonic()
    out = receipt_path or (ARTIFACTS_DIR / "run_receipt.json")
    tracker = ProgressTracker(
        receipt_path=out,
        started_monotonic=started,
        seed=seed,
        mode=mode,
        arms=sorted(arm_set),
        hardware=hw,
    )
    if enable_progress:
        install_signal_handlers(tracker)
        tracker.start_heartbeat()

    ngram_cfg = None
    nanochat_model = None
    nanochat_build = None
    nanochat_train_stats = None
    nanochat_tok_hash = None
    nc_tokenizer = None
    nc_token_bytes = None
    val_bpb: dict[str, float] = {}
    main_token_bytes = None

    try:
        tracker.update(stage="build_manifest", step=0, tokens_seen=0)
        manifest = ensure_manifest(
            manifest_path=manifest_path,
            catalog_path=catalog_path,
            rebuild=rebuild_manifest,
            fixture_dir=fixture_dir,
            use_network=use_network,
            expected_sha256=expected_manifest_sha256,
        )
        corpus_hash = manifest.file_hash(manifest_path)
        tracker.update(corpus_manifest_sha256=corpus_hash)
        tracker.complete_stage("build_manifest", peak_rss_mib=peak_rss_mib())

        tracker.update(stage="tokenizer")
        tokenizer, tok_hash = train_tokenizer(manifest, fixture_dir=fixture_dir)
        tok_path = ARTIFACTS_DIR / "tokenizer" / "tokenizer.json"
        tokenizer = load_tokenizer(tok_path)
        tracker.update(tokenizer_sha256=tok_hash)
        tracker.complete_stage("tokenizer", peak_rss_mib=peak_rss_mib())

        if use_nanochat:
            main_token_bytes = token_bytes_table_huggingface(tokenizer, tokenizer.get_vocab_size())

        train_texts = [t for _, t in texts_for_split(manifest, "train", fixture_dir=fixture_dir)]
        val_texts = [t for _, t in texts_for_split(manifest, "validation", fixture_dir=fixture_dir)]
        test_pairs = texts_for_split(manifest, "test", fixture_dir=fixture_dir)
        if mode == "canary" and test_pairs:
            raise ValueError("Canary mode must not include test-split books")

        for text in train_texts[:2]:
            round_trip_check(tokenizer, text)

        train_ids = None
        val_ids = None
        train_seqs: list | None = None
        val_seqs: list | None = None
        if need_v1_encodings:
            tracker.update(stage="encode_corpus")
            train_ids = encode_corpus(tokenizer, train_texts)
            val_ids = encode_corpus(tokenizer, val_texts)
            train_seqs = [encode_corpus(tokenizer, [t]) for t in train_texts]
            val_seqs = [encode_corpus(tokenizer, [t]) for t in val_texts]
            tracker.complete_stage("encode_corpus", peak_rss_mib=peak_rss_mib())

        device = torch_device
        abort_kwargs = {
            "seed": seed,
            "mode": mode,
            "arms": sorted(arm_set),
            "hardware": hw,
            "git_commit": tracker._git_commit,
            "runtime_info": runtime_info,
            "runtime_seconds": time.monotonic() - started,
            "corpus_manifest_sha256": corpus_hash,
            "tokenizer_sha256": tok_hash,
        }
        if device.type == "cuda":
            tracker.update(stage="cuda_preflight", force_flush=True)
            maybe_run_cuda_preflight(
                tokenizer=tokenizer,
                test_pairs=test_pairs,
                device=device,
                receipt_path=out,
                abort_receipt_kwargs=abort_kwargs,
            )
            tracker.complete_stage("cuda_preflight", peak_rss_mib=peak_rss_mib())
        upload_gcs_results(
            hard_gate=True,
            milestone="post_preflight",
            receipt_path=out,
            abort_receipt_kwargs=abort_kwargs,
        )
        model = None
        train_stats = None

        if "transformer" in arm_set:
            def on_train_step(step: int, tokens: int, loss: float) -> None:
                tracker.update(
                    stage="transformer_train",
                    step=step,
                    tokens_seen=tokens,
                    train_loss_nats=loss,
                )

            tracker.update(stage="transformer_train", step=0, tokens_seen=0, force_flush=True)
            if train_ids is None or val_ids is None:
                raise RuntimeError("transformer arm requires encoded train/val ids")
            model, train_stats = train_transformer(
                train_texts,
                val_texts,
                tokenizer,
                seed=seed,
                device=device,
                train_ids=train_ids,
                val_ids=val_ids,
                on_step=on_train_step,
            )
            tracker.update(
                tokens_seen=train_stats.tokens_processed,
                stage="transformer_train",
                force_flush=True,
            )
            tracker.complete_stage("transformer_train", peak_rss_mib=peak_rss_mib())
            upload_gcs_results(milestone="transformer_train")

        ngram = None
        if "ngram" in arm_set or "transformer" in arm_set:
            ngram_metrics: dict[str, float] = {}

            def _record_ngram_peak(peak_mib: float, wall_s: float) -> None:
                ngram_metrics["peak_rss_mib"] = peak_mib
                ngram_metrics["wall_seconds"] = wall_s

            tracker.update(stage="ngram_fit", force_flush=True)
            if train_seqs is None or val_seqs is None:
                raise RuntimeError("ngram arm requires encoded train/val sequences")
            ngram_cfg, ngram, peak_rss = fit_tune_with_peak_rss(
                train_seqs,
                val_seqs,
                orders=NGRAM_ORDERS,
                on_complete=_record_ngram_peak,
            )
            print(
                f"NGRAM peak_rss_mib={peak_rss:.1f} fit_tune_seconds={ngram_metrics.get('wall_seconds', 0):.1f}",
                flush=True,
            )
            tracker.complete_stage("ngram_fit", peak_rss_mib=peak_rss)
            upload_gcs_results(milestone="ngram_fit")

        if use_nanochat:
            from gutenberg_experiment.nanochat import nanochat_pin
            from gutenberg_experiment.nanochat.model import assert_param_budget, build_gpt_for_budget
            from gutenberg_experiment.tokenizer.nanochat_bpe import (
                encode_corpus_nanochat,
                load_nanochat_bpe,
                nanochat_token_bytes,
                train_nanochat_bpe,
            )
            from gutenberg_experiment.eval.bpb import bpb_gpt_model, bpb_ngram_on_targets
            from gutenberg_experiment.training.train_nanochat import train_nanochat_gpt

            # Drop v1 encodings before nanochat so peak RSS does not stack on the v1 high-water mark.
            if train_ids is not None:
                del train_ids, val_ids, train_seqs, val_seqs
                train_ids = val_ids = train_seqs = val_seqs = None
                gc.collect()

            def on_nanochat_step(step: int, tokens: int, loss: float) -> None:
                tracker.update(
                    stage="nanochat_train",
                    step=step,
                    tokens_seen=tokens,
                    train_loss_nats=loss,
                )

            def on_nanochat_stage(name: str) -> None:
                tracker.update(stage=name, force_flush=True)

            tracker.update(
                stage="nanochat_bpe",
                step=0,
                tokens_seen=0,
                train_loss_nats=None,
                force_flush=True,
            )
            nc_tokenizer, nanochat_tok_hash = train_nanochat_bpe(
                manifest, fixture_dir=fixture_dir, train_texts=train_texts
            )
            nc_tokenizer = load_nanochat_bpe()
            nc_token_bytes = nanochat_token_bytes(nc_tokenizer)
            tracker.update(stage="nanochat_model", force_flush=True)
            nanochat_model, nanochat_build = build_gpt_for_budget()
            assert_param_budget(nanochat_build)
            nanochat_model.to(device)
            nanochat_model, nanochat_train_stats = train_nanochat_gpt(
                nanochat_model,
                nanochat_build,
                train_texts,
                val_texts,
                nc_tokenizer,
                seed=seed,
                device=device,
                on_step=on_nanochat_step,
                on_stage=on_nanochat_stage,
            )
            tracker.update(
                tokens_seen=nanochat_train_stats.tokens_processed,
                step=nanochat_train_stats.steps,
                stage="nanochat_train",
                force_flush=True,
            )
            tracker.complete_stage("nanochat_train", peak_rss_mib=peak_rss_mib())
            upload_gcs_results(milestone="nanochat_train")

            if val_texts and main_token_bytes is not None:
                tracker.update(stage="nanochat_val_score", force_flush=True)
                val_ids_main = tokenize_book(tokenizer, val_texts[0])
                val_tgt = build_scoring_windows(val_ids_main, book_id=0, max_len=MAX_SEQ_LEN)
                if model is not None:
                    val_bpb["transformer"] = score_book_with_optional_models(
                        entry_id=0,
                        main_targets=val_tgt,
                        main_token_bytes=main_token_bytes,
                        ngram=None,
                        transformer_model=model,
                        nanochat_model=None,
                        nanochat_targets=None,
                        nanochat_token_bytes=None,
                        device=device,
                    ).transformer_bpb or float("nan")
                if ngram is not None:
                    val_bpb["ngram"] = bpb_ngram_on_targets(ngram, val_tgt, main_token_bytes)
                if nanochat_model is not None and nc_tokenizer is not None and nc_token_bytes is not None:
                    nc_val_ids = encode_corpus_nanochat(nc_tokenizer, [val_texts[0]])
                    nc_val_tgt = build_scoring_windows(nc_val_ids, book_id=0, max_len=MAX_SEQ_LEN)
                    val_bpb["nanochat"] = bpb_gpt_model(
                        nanochat_model, nc_val_tgt, nc_token_bytes, device
                    )

        del train_ids, val_ids, train_seqs, val_seqs, train_texts, val_texts
        gc.collect()

        book_scores: list[BookScore] = []
        if test_pairs:
            tracker.update(stage="test_eval", force_flush=True)
            if use_nanochat:
                tracker.update(stage="nanochat_test_score", force_flush=True)
            eval_peak = peak_rss_mib()
            for entry, text in test_pairs:
                ids = tokenize_book(tokenizer, text)
                tgt = build_scoring_windows(
                    ids,
                    book_id=entry.gutenberg_id,
                    max_len=MAX_SEQ_LEN,
                )
                if use_nanochat and main_token_bytes is not None:
                    nc_tgt = None
                    if nanochat_model is not None and nc_tokenizer is not None:
                        from gutenberg_experiment.tokenizer.nanochat_bpe import encode_corpus_nanochat

                        nc_ids = encode_corpus_nanochat(nc_tokenizer, [text])
                        nc_tgt = build_scoring_windows(
                            nc_ids,
                            book_id=entry.gutenberg_id,
                            max_len=MAX_SEQ_LEN,
                        )
                    book_scores.append(
                        score_book_with_optional_models(
                            entry_id=entry.gutenberg_id,
                            main_targets=tgt,
                            main_token_bytes=main_token_bytes,
                            ngram=ngram,
                            transformer_model=model,
                            nanochat_model=nanochat_model,
                            nanochat_targets=nc_tgt,
                            nanochat_token_bytes=nc_token_bytes,
                            device=device,
                        )
                    )
                else:
                    t_loss = (
                        score_transformer_batched(model, tgt, device) if model is not None else None
                    )
                    n_loss = score_ngram_on_targets(ngram, tgt) if ngram is not None else None
                    book_scores.append(
                        BookScore(
                            gutenberg_id=entry.gutenberg_id,
                            transformer_nats_per_token=t_loss,
                            ngram_nats_per_token=n_loss,
                        )
                    )
                del tgt, ids
                gc.collect()
                eval_peak = max(eval_peak, peak_rss_mib())
                tracker.update(
                    per_book=[
                        {
                            "gutenberg_id": s.gutenberg_id,
                            **{
                                k: v
                                for k, v in {
                                    "transformer_nats_per_token": s.transformer_nats_per_token,
                                    "ngram_nats_per_token": s.ngram_nats_per_token,
                                    "nanochat_nats_per_token": s.nanochat_nats_per_token,
                                    "transformer_bpb": s.transformer_bpb,
                                    "ngram_bpb": s.ngram_bpb,
                                    "nanochat_bpb": s.nanochat_bpb,
                                }.items()
                                if v is not None
                            },
                        }
                        for s in book_scores
                    ],
                    force_flush=True,
                )
            tracker.complete_stage("test_eval", peak_rss_mib=eval_peak)

        if book_scores and "transformer" in arm_set and "ngram" in arm_set:
            pass_eval = finalize_pass_bar(
                evaluate_pass_bar(book_scores),
                train_stats=train_stats,
                integrity_ok=True,
            )
        elif book_scores:
            pass_eval = finalize_pass_bar(
                evaluate_pass_bar(book_scores) if book_scores else {"pass": False},
                train_stats=train_stats,
                integrity_ok=bool(book_scores),
            )
        else:
            pass_eval = finalize_pass_bar(
                {"pass": False, "note": "no test split"},
                train_stats=train_stats,
                integrity_ok=False,
            )

        runtime = time.monotonic() - started
        tokens_processed = (
            train_stats.tokens_processed
            if train_stats is not None
            else (
                nanochat_train_stats.tokens_processed
                if nanochat_train_stats is not None
                else 0
            )
        )

        nanochat_receipt = None
        if nanochat_build is not None and nanochat_train_stats is not None:
            pin = nanochat_pin()
            nanochat_receipt = {
                **nanochat_build.to_receipt_dict(pin=pin),
                "tokens_processed": nanochat_train_stats.tokens_processed,
                "wall_seconds": nanochat_train_stats.wall_seconds,
                "stopped_reason": nanochat_train_stats.stopped_reason,
                "stopping_cap": nanochat_train_stats.stopping_cap,
            }

        tracker.update(status="complete", stage="done", pass_bar=pass_eval)

        per_book_out: list[dict[str, object]] = []
        for s in book_scores:
            if use_nanochat:
                per_book_out.append(
                    {
                        "gutenberg_id": s.gutenberg_id,
                        **{
                            k: v
                            for k, v in {
                                "transformer_nats_per_token": s.transformer_nats_per_token,
                                "ngram_nats_per_token": s.ngram_nats_per_token,
                                "nanochat_nats_per_token": s.nanochat_nats_per_token,
                                "transformer_bpb": s.transformer_bpb,
                                "ngram_bpb": s.ngram_bpb,
                                "nanochat_bpb": s.nanochat_bpb,
                            }.items()
                            if v is not None
                        },
                    }
                )
            else:
                per_book_out.append(
                    {
                        "gutenberg_id": s.gutenberg_id,
                        "transformer_nats_per_token": s.transformer_nats_per_token,
                        "ngram_nats_per_token": s.ngram_nats_per_token,
                    }
                )

        bits_per_byte: dict[str, object] = {}
        if use_nanochat:
            bits_per_byte = {
                "validation": val_bpb,
                "test_mean": {
                    arm: mean_unweighted(book_scores, f"{arm}_bpb")
                    for arm in ("transformer", "ngram", "nanochat")
                    if any(getattr(s, f"{arm}_bpb") is not None for s in book_scores)
                },
            }

        receipt = RunReceipt(
            git_commit=tracker._git_commit,
            corpus_manifest_sha256=corpus_hash,
            tokenizer_sha256=tok_hash,
            seed=seed,
            hardware=hw,
            runtime_seconds=runtime,
            tokens_processed=tokens_processed,
            per_book=per_book_out,
            pass_bar=pass_eval,
            mode=mode,
            status="complete",
            stage="done",
            last_completed_stage="test_eval" if book_scores else "transformer_train",
            ngram_order=ngram_cfg.order if ngram_cfg is not None else None,
            stage_peak_rss_mib=dict(tracker._state.get("stage_peak_rss_mib", {})),
            arms=sorted(arm_set),
            bits_per_byte=bits_per_byte,
            nanochat=nanochat_receipt,
            nanochat_tokenizer_sha256=nanochat_tok_hash,
            device=runtime_info["device"],
            nanochat_compute_dtype=runtime_info["nanochat_compute_dtype"],
            torch_compile=runtime_info["torch_compile"],
            torch_version=runtime_info["torch_version"],
            torch_cuda_version=runtime_info["torch_cuda_version"],
            python_version=runtime_info["python_version"],
            image=runtime_info.get("image"),
        )
        receipt.write(out)
        return receipt
    finally:
        tracker.stop()
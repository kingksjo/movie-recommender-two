"""PyTorch vectorized training loop and batched beam evaluation for Phase 4 GRID."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.eval.rec_eval import evaluate_beam_predictions
from src.grid.model import GRIDConfig, GRIDTransformer
from src.grid.sequences import SequenceSplit, iter_vectorized_sid_batches
from src.grid.vocab import SIDTable


@dataclass(frozen=True)
class TrainConfig:
    """Training & evaluation settings for one Phase 4 GRID run (tuned for Colab T4 / L4)."""

    epochs: int = 12
    batch_size: int = 1024
    eval_batch_size: int = 128
    lr: float = 1.5e-3
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    max_windows_per_user: int | None = 8
    beam_width: int = 50
    val_max_samples: int = 10_000
    test_max_samples: int | None = 25_000
    eval_every: int = 1
    early_stop_patience: int = 4
    log_every_steps: int = 250
    seed: int = 42
    use_amp: bool = True


def _select_amp(dev: torch.device, use_amp: bool) -> tuple[bool, torch.dtype]:
    """Select native hardware AMP dtype.

    IMPORTANT: On Tesla T4 (Turing, SM 7.5), `torch.cuda.is_bf16_supported()` can return
    True via slow software emulation. Native BF16 Tensor Cores require Ampere (SM >= 8.0,
    e.g. L4 / A100); on T4 we must use FP16 + GradScaler to hit full Tensor Core speed.
    """
    if not (use_amp and dev.type == "cuda"):
        return False, torch.float32
    major, _ = torch.cuda.get_device_capability(dev)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _subsample_eval(
    prefixes: np.ndarray,
    targets: np.ndarray,
    max_samples: int | None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    if max_samples is None or len(targets) <= max_samples:
        return prefixes, targets
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(targets), size=max_samples, replace=False)
    idx.sort()
    return prefixes[idx], targets[idx]


@torch.no_grad()
def predict_beams_batched(
    model: GRIDTransformer,
    prefixes_movie_ids: np.ndarray,
    sid_table: SIDTable,
    beam_width: int = 50,
    batch_size: int = 128,
    device: torch.device | str = "cuda",
    use_amp: bool = True,
) -> np.ndarray:
    """Run batched free-form beam search over `(N, L)` movieId prefixes -> `(N, beam_width, 3)` codes."""
    dev = torch.device(device)
    model.eval()
    src_tokens_all = sid_table.encode_padded_prefixes(prefixes_movie_ids)
    n = len(src_tokens_all)
    out = np.empty((n, beam_width, 3), dtype=np.int32)

    amp_enabled, amp_dtype = _select_amp(dev, use_amp)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_src = torch.from_numpy(src_tokens_all[start:end]).to(dev, dtype=torch.long, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            codes, _ = model.generate_beam(batch_src, beam_width=beam_width)
        out[start:end] = codes.cpu().numpy().astype(np.int32)
    return out


def evaluate_split(
    model: GRIDTransformer,
    prefixes: np.ndarray,
    targets: np.ndarray,
    sid_table: SIDTable,
    beam_width: int = 50,
    batch_size: int = 128,
    device: torch.device | str = "cuda",
    ks: Sequence[int] = (5, 10, 20),
    eval_prefix2: bool = True,
    compute_macro: bool = False,
    use_amp: bool = True,
) -> tuple[dict[str, dict[str, float]], np.ndarray]:
    """Generate beams and compute exact + Level-2 metrics on a split."""
    beams = predict_beams_batched(
        model=model,
        prefixes_movie_ids=prefixes,
        sid_table=sid_table,
        beam_width=beam_width,
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
    )
    metrics = evaluate_beam_predictions(
        beam_codes=beams,
        targets=targets,
        sid_table=sid_table,
        history_prefixes=prefixes,
        ks=ks,
        exclude_history=True,
        eval_prefix2=eval_prefix2,
        compute_macro=compute_macro,
    )
    return metrics, beams


def train_grid_model(
    split: SequenceSplit,
    sid_table: SIDTable,
    model_cfg: GRIDConfig = GRIDConfig(),
    train_cfg: TrainConfig = TrainConfig(),
    ckpt_path: Path | str | None = None,
    device: torch.device | str | None = None,
    verbose: bool = True,
) -> dict:
    """Train one Phase 4 GRID Transformer and evaluate seen + 100-movie cold-start splits."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled, amp_dtype = _select_amp(dev, train_cfg.use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)

    model = GRIDTransformer(config=model_cfg, vocab=sid_table.vocab).to(dev)

    # Probe epoch-1 window count to initialize cosine LR schedule accurately
    n_windows_est, _ = iter_vectorized_sid_batches(
        split=split,
        tok_lut=sid_table._tok_lut,
        pad_id=sid_table.vocab.pad_id,
        batch_size=train_cfg.batch_size,
        max_windows_per_user=train_cfg.max_windows_per_user,
        shuffle=False,
        seed=train_cfg.seed,
    )
    steps_per_epoch = max(1, math.ceil(n_windows_est / train_cfg.batch_size))
    total_steps = steps_per_epoch * train_cfg.epochs
    warmup_steps = max(1, int(total_steps * train_cfg.warmup_ratio))

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    val_pref, val_tgt = _subsample_eval(split.val_prefixes, split.val_targets, train_cfg.val_max_samples, seed=train_cfg.seed)
    test_pref, test_tgt = _subsample_eval(split.test_prefixes, split.test_targets, train_cfg.test_max_samples, seed=train_cfg.seed)

    if verbose:
        amp_label = str(amp_dtype).replace("torch.", "") if amp_enabled else "fp32"
        print("=" * 76, flush=True)
        print(
            f"GRID Run: {sid_table.name} | device={dev} ({amp_label}) | params={model.count_parameters():,} | "
            f"windows/epoch={n_windows_est:,} | steps/epoch={steps_per_epoch:,}",
            flush=True,
        )

    best_val_r10 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history_log: list[dict] = []
    t_start = time.time()
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, train_cfg.epochs + 1):
        n_win, batch_iter = iter_vectorized_sid_batches(
            split=split,
            tok_lut=sid_table._tok_lut,
            pad_id=sid_table.vocab.pad_id,
            batch_size=train_cfg.batch_size,
            max_windows_per_user=train_cfg.max_windows_per_user,
            shuffle=True,
            seed=train_cfg.seed + (epoch - 1) * 1009,
        )
        ep_steps = max(1, math.ceil(n_win / train_cfg.batch_size))

        model.train()
        ep_loss = 0.0
        n_batches = 0
        seen_examples = 0
        t_ep = time.time()
        last_log_t = t_ep

        for src_np, tgt_np in batch_iter:
            src_b = torch.from_numpy(src_np).to(dev, dtype=torch.long, non_blocking=True)
            tgt_b = torch.from_numpy(tgt_np).to(dev, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                _, loss = model(src_b, tgt_b)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                optimizer.step()

            scheduler.step()
            ep_loss += float(loss.item())
            n_batches += 1
            seen_examples += len(src_np)

            now = time.time()
            if verbose and (
                n_batches % train_cfg.log_every_steps == 0
                or n_batches == 1
                or (now - last_log_t) >= 20.0
            ):
                elapsed = max(now - t_ep, 1e-6)
                rate = seen_examples / elapsed
                eta_min = ((ep_steps - n_batches) * (elapsed / n_batches)) / 60.0
                pct = 100.0 * n_batches / ep_steps
                print(
                    f"  [Ep {epoch:02d}] step {n_batches:4d}/{ep_steps} ({pct:5.1f}%) | "
                    f"loss={ep_loss / n_batches:.4f} | {rate:,.0f} ex/s | ETA {eta_min:.1f}m",
                    flush=True,
                )
                last_log_t = now

        avg_loss = ep_loss / max(n_batches, 1)
        ep_sec = time.time() - t_ep

        rec = {"epoch": epoch, "train_loss": round(avg_loss, 4), "epoch_sec": round(ep_sec, 1)}

        if epoch % train_cfg.eval_every == 0 or epoch == train_cfg.epochs:
            t_val = time.time()
            val_metrics, _ = evaluate_split(
                model=model,
                prefixes=val_pref,
                targets=val_tgt,
                sid_table=sid_table,
                beam_width=train_cfg.beam_width,
                batch_size=train_cfg.eval_batch_size,
                device=dev,
                eval_prefix2=False,
                compute_macro=False,
                use_amp=train_cfg.use_amp,
            )
            val_sec = time.time() - t_val
            val_r10 = val_metrics["exact"]["recall@10"]
            val_n10 = val_metrics["exact"]["ndcg@10"]
            rec["val_recall@10"] = round(val_r10, 5)
            rec["val_ndcg@10"] = round(val_n10, 5)
            rec["val_valid_beam_rate"] = round(val_metrics["sid_diagnostics"]["valid_catalog_beam_rate"], 4)

            if val_r10 > best_val_r10:
                best_val_r10 = val_r10
                best_epoch = epoch
                bad_epochs = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if ckpt_path is not None:
                    p = Path(ckpt_path)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "model_state": best_state,
                            "model_cfg": asdict(model_cfg),
                            "train_cfg": asdict(train_cfg),
                            "sid_name": sid_table.name,
                            "best_epoch": best_epoch,
                            "best_val_recall@10": best_val_r10,
                        },
                        p,
                    )
            else:
                bad_epochs += 1

            if verbose:
                print(
                    f"==> Epoch {epoch:02d}/{train_cfg.epochs:02d} DONE | loss={avg_loss:.4f} | "
                    f"val R@10={val_r10:.4f} NDCG@10={val_n10:.4f} | "
                    f"valid_beam={rec['val_valid_beam_rate']:.2%} | train={ep_sec:.1f}s val={val_sec:.1f}s"
                    + (" *BEST*" if epoch == best_epoch else ""),
                    flush=True,
                )

            if bad_epochs >= train_cfg.early_stop_patience:
                if verbose:
                    print(
                        f"  Early stopping at epoch {epoch} (best epoch={best_epoch}, R@10={best_val_r10:.4f})",
                        flush=True,
                    )
                break
        elif verbose:
            print(f"==> Epoch {epoch:02d}/{train_cfg.epochs:02d} DONE | loss={avg_loss:.4f} | {ep_sec:.1f}s", flush=True)

        history_log.append(rec)

    # Restore best checkpoint for final Seen + Cold-Start evaluation
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(dev)

    if verbose:
        print(
            f"Evaluating best checkpoint (epoch {best_epoch}) on Seen ({len(test_tgt):,}) + "
            f"Cold-Start ({len(split.cold_targets):,})...",
            flush=True,
        )

    seen_metrics, seen_beams = evaluate_split(
        model=model,
        prefixes=test_pref,
        targets=test_tgt,
        sid_table=sid_table,
        beam_width=train_cfg.beam_width,
        batch_size=train_cfg.eval_batch_size,
        device=dev,
        eval_prefix2=True,
        compute_macro=False,
        use_amp=train_cfg.use_amp,
    )

    cold_metrics, cold_beams = evaluate_split(
        model=model,
        prefixes=split.cold_prefixes,
        targets=split.cold_targets,
        sid_table=sid_table,
        beam_width=train_cfg.beam_width,
        batch_size=train_cfg.eval_batch_size,
        device=dev,
        eval_prefix2=True,
        compute_macro=True,
        use_amp=train_cfg.use_amp,
    )

    total_sec = time.time() - t_start
    if verbose:
        print(
            f"  SEEN Exact   | R@10={seen_metrics['exact']['recall@10']:.4f} | "
            f"NDCG@10={seen_metrics['exact']['ndcg@10']:.4f} | MRR@20={seen_metrics['exact']['mrr@20']:.4f}",
            flush=True,
        )
        print(
            f"  COLD Exact   | R@10={cold_metrics['exact']['recall@10']:.4f} (macro {cold_metrics['exact']['macro_recall@10']:.4f}) | "
            f"NDCG@10={cold_metrics['exact']['ndcg@10']:.4f}",
            flush=True,
        )
        print(
            f"  COLD L2-All  | R@10={cold_metrics['prefix2_all']['recall@10']:.4f} (macro {cold_metrics['prefix2_all']['macro_recall@10']:.4f}) | "
            f"NDCG@10={cold_metrics['prefix2_all']['ndcg@10']:.4f}",
            flush=True,
        )
        print(
            f"  COLD L2-Day1 | R@10={cold_metrics['prefix2_coldstart']['recall@10']:.4f} (macro {cold_metrics['prefix2_coldstart']['macro_recall@10']:.4f}) | "
            f"NDCG@10={cold_metrics['prefix2_coldstart']['ndcg@10']:.4f}",
            flush=True,
        )
        print(
            f"  COLD Street  | c0_hit@10={cold_metrics['sid_diagnostics']['c0_hit@10_beam']:.2%} | "
            f"(c0,c1)_hit@10={cold_metrics['sid_diagnostics']['c0c1_hit@10_beam']:.2%} | "
            f"(c0,c1)_hit@{train_cfg.beam_width}={cold_metrics['sid_diagnostics']['c0c1_hit@all_beam']:.2%} | "
            f"total={total_sec/60:.1f} min",
            flush=True,
        )

    return {
        "sid_name": sid_table.name,
        "best_epoch": best_epoch,
        "best_val_recall@10": best_val_r10,
        "total_minutes": round(total_sec / 60.0, 2),
        "history": history_log,
        "seen": seen_metrics,
        "coldstart": cold_metrics,
        "seen_beams": seen_beams,
        "cold_beams": cold_beams,
        "model": model,
    }

"""LoRA personalization trainer & evaluator for silent Auto-AVSR on Apple Silicon M1 (8 GB)."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download

from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
from eval_baseline import load_eval_sentences, record_eval_clips, word_error_rate
from lora import inject_lora, load_lora, save_lora
from pipelines.pipeline import InferencePipeline


def load_tokenizer(units_path: Path) -> tuple[spm.SentencePieceProcessor, dict[str, int]]:
    sp_path = hf_hub_download(
        repo_id="aaahmet/silent-lip-reader-model", filename="unigram5000.model"
    )
    sp = spm.SentencePieceProcessor()
    sp.load(sp_path)

    token_list = (
        ["<blank>"]
        + [line.split()[0] for line in units_path.read_text(encoding="utf-8").splitlines()]
        + ["<eos>"]
    )
    token_to_id = {tok: idx for idx, tok in enumerate(token_list)}
    return sp, token_to_id


def encode_text(text: str, sp: spm.SentencePieceProcessor, token_to_id: dict[str, int]) -> list[int]:
    # LRS3 unigram5000 uses uppercase normalized text
    clean = " ".join(text.upper().replace(",", "").replace(".", "").replace("?", "").replace("!", "").split())
    pieces = sp.encode(clean, out_type=str)
    ids = [token_to_id[p] for p in pieces if p in token_to_id]
    if not ids:
        raise ValueError(f"Empty token sequence for text: {text!r}")
    return ids


def augment_video(video_tensor: torch.Tensor, speed_perturb: bool = False) -> torch.Tensor:
    """Lightweight VSR visual augmentation (speed perturb, horizontal flip, brightness jitter, time mask)."""
    v = video_tensor.clone()
    # 0. Optional temporal speed perturbation (0.85x - 1.15x) to bridge voiced vs silent pacing
    if speed_perturb and v.shape[1] >= 16 and random.random() < 0.7:
        rate = random.uniform(0.85, 1.15)
        new_t = max(12, int(round(v.shape[1] / rate)))
        idxs = torch.linspace(0, v.shape[1] - 1, new_t).round().long()
        v = torch.index_select(v, dim=1, index=idxs)
    # 1. Random horizontal flip (50% - lips are left-right symmetric)
    if random.random() < 0.5:
        v = torch.flip(v, dims=[-1])
    # 2. Mild contrast / brightness jitter
    scale = random.uniform(0.90, 1.10)
    shift = random.uniform(-0.10, 0.10)
    v = v * scale + shift
    # 3. Mild time masking (1 short span of 3-6 frames)
    t_len = v.shape[1]
    if t_len > 25 and random.random() < 0.5:
        mask_w = random.randint(3, min(6, t_len // 6))
        t0 = random.randint(0, t_len - mask_w)
        v[:, t0 : t0 + mask_w] = 0.0
    return v


def prepare_cached_dataset(
    pipeline: InferencePipeline,
    manifest: list[dict],
    cache_dir: Path,
    sp: spm.SentencePieceProcessor,
    token_to_id: dict[str, int],
) -> list[tuple[torch.Tensor, list[int], str, str]]:
    """Extract and cache 88x88 mouth-crop tensors so MediaPipe runs only once."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    items: list[tuple[torch.Tensor, list[int], str, str]] = []

    for entry in manifest:
        clip_path = Path(entry["clip"])
        text = entry["text"]
        source = entry.get("source", "unknown")
        if not clip_path.exists():
            continue
        cache_file = cache_dir / f"{clip_path.stem}.pt"
        if cache_file.exists():
            video_tensor = torch.load(cache_file, map_location="cpu", weights_only=True)
        else:
            print(f"  Extracting mouth ROI: {clip_path.name} ...")
            landmarks = pipeline.process_landmarks(str(clip_path), None)
            video_tensor = pipeline.dataloader.load_data(str(clip_path), landmarks)
            torch.save(video_tensor.cpu(), cache_file)

        token_ids = encode_text(text, sp, token_to_id)
        items.append((video_tensor, token_ids, text, source))

    return items


def compute_avsr_loss(
    e2e: torch.nn.Module,
    video_tensor: torch.Tensor,
    token_ids: list[int],
    device: torch.device,
    ctc_weight: float = 0.3,
) -> torch.Tensor:
    """Compute joint CTC + label-smoothed attention loss for a single utterance."""
    x = video_tensor.unsqueeze(0).to(device)  # [1, C, T, H, W]
    enc_out, enc_mask = e2e.encoder(x, None)  # [1, T', D]
    hlens = torch.tensor([enc_out.size(1)], dtype=torch.long, device=device)

    sos = e2e.odim - 1
    eos = e2e.odim - 1

    ys = torch.tensor(token_ids, dtype=torch.long, device=device)
    ys_pad = ys.unsqueeze(0)  # [1, L]

    # 1. CTC loss (keep tiny CTC head on CPU when training on MPS, since MPS lacks ctc_loss)
    if device.type == "mps":
        e2e.ctc.to("cpu")
        loss_ctc = e2e.ctc(enc_out.cpu(), hlens.cpu(), ys_pad.cpu()).to(device)
    else:
        loss_ctc = e2e.ctc(enc_out, hlens, ys_pad)

    # 2. Autoregressive attention decoder loss (teacher forcing)
    ys_in = torch.cat([torch.tensor([sos], dtype=torch.long, device=device), ys]).unsqueeze(0)
    ys_out = torch.cat([ys, torch.tensor([eos], dtype=torch.long, device=device)]).unsqueeze(0)
    tgt_mask = subsequent_mask(ys_in.size(1), device=device).unsqueeze(0)

    pred_pad, _ = e2e.decoder(ys_in, tgt_mask, enc_out, enc_mask)
    loss_att = e2e.criterion(pred_pad, ys_out)

    return ctc_weight * loss_ctc + (1.0 - ctc_weight) * loss_att


def evaluate_clips(
    pipeline: InferencePipeline,
    eval_script: Path,
    eval_dir: Path,
    label: str,
) -> float:
    sentences = load_eval_sentences(eval_script)
    total_edits = 0
    total_words = 0
    print(f"\n================= {label} =================")
    for idx, ref in enumerate(sentences, start=1):
        clip = eval_dir / f"eval_{idx:02d}.mp4"
        if not clip.exists():
            continue
        t0 = time.perf_counter()
        hyp = pipeline(str(clip))
        dt = time.perf_counter() - t0
        edits, n_words = word_error_rate(ref, hyp)
        total_edits += edits
        total_words += n_words
        wer = 100.0 * edits / max(n_words, 1)
        print(f"\n[{idx}] ({dt:.1f}s) WER: {wer:.1f}%")
        print(f"  REF: {ref}")
        print(f"  HYP: {hyp}")
    overall = 100.0 * total_edits / max(total_words, 1)
    print("\n===========================================================")
    print(f"{label} OVERALL WER: {overall:.1f}% ({total_edits}/{total_words} word errors)")
    print("===========================================================")
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA personalization for silent Auto-AVSR")
    parser.add_argument("--record", action="store_true", help="Record calibration clips via webcam first")
    parser.add_argument("--train-script", type=Path, default=Path("train_script.txt"))
    parser.add_argument("--train-dir", type=Path, default=Path("train_clips"))
    parser.add_argument("--count", type=int, default=25, help="Number of calibration sentences to record")
    parser.add_argument("--eval-script", type=Path, default=Path("eval_script.txt"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval_clips"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.05, help="LoRA dropout rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--patience", type=int, default=0, help="Early stopping patience in epochs (0=disabled)")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--adapter-out", type=Path, default=Path("lora_adapter.pt"))
    parser.add_argument("--device", type=str, default="mps", help="Training device: mps (M1 GPU) or cpu")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--augment", action="store_true", help="Enable visual data augmentation during training")
    parser.add_argument("--speed-perturb", action="store_true", help="Enable 0.85x-1.15x temporal speed perturbation")
    parser.add_argument("--silent-repeat", type=int, default=2, help="Upweight silent_webcam clips by this factor")
    parser.add_argument("--encoder-only", action="store_true", help="Inject LoRA only into visual Conformer encoder (freeze decoder)")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved adapter")
    args = parser.parse_args()

    manifest_path = args.train_dir / "manifest.json"

    if args.record:
        sentences = load_eval_sentences(args.train_script)[: args.count]
        recorded = record_eval_clips(sentences, out_dir=args.train_dir, camera_idx=args.camera)
        manifest = [{"clip": str(p), "text": s} for s, p in recorded]
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\nSaved {len(manifest)} calibration clips -> {manifest_path}")
        if not manifest:
            return

    config_path = Path("configs/LRS3_V_WER19.1.ini")
    units_path = Path("pipelines/tokens/unigram5000_units.txt")

    print("Loading Auto-AVSR base model...")
    pipeline = InferencePipeline(
        str(config_path), detector="mediapipe", face_track=True, device="cpu"
    )
    e2e = pipeline.model.model
    prefix = "encoder." if args.encoder_only else ""
    suffixes = ("linear_q", "linear_k", "linear_v", "linear_out") if args.encoder_only else ("linear_q", "linear_v", "linear_out")
    trainable, total = inject_lora(
        e2e,
        rank=args.rank,
        alpha=args.rank * 2.0,
        dropout=args.dropout,
        target_suffixes=suffixes,
        name_prefix=prefix,
    )
    scope = "encoder-only" if args.encoder_only else "encoder+decoder"
    print(f"Injected LoRA ({scope}, rank={args.rank}): {trainable:,} / {total:,} params trainable ({100.0*trainable/total:.2f}%)")

    if args.eval_only:
        load_lora(e2e, args.adapter_out)
        e2e.eval()
        evaluate_clips(pipeline, args.eval_script, args.eval_dir, "AFTER-LoRA SILENT EVAL")
        return

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No calibration manifest at {manifest_path}. Run with --record first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sp, token_to_id = load_tokenizer(units_path)

    print(f"\nPreparing {len(manifest)} mouth-crop training tensors...")
    dataset = prepare_cached_dataset(
        pipeline, manifest, cache_dir=args.train_dir / "cache", sp=sp, token_to_id=token_to_id
    )
    if not dataset:
        raise RuntimeError("No valid training clips found.")

    # Prepare held-out eval tensors for per-epoch validation loss tracking
    eval_items: list[tuple[torch.Tensor, list[int], str, str]] = []
    if args.eval_dir.exists():
        eval_sents = load_eval_sentences(args.eval_script)
        eval_manifest = [
            {"clip": str(args.eval_dir / f"eval_{i:02d}.mp4"), "text": s, "source": "eval"}
            for i, s in enumerate(eval_sents, start=1)
            if (args.eval_dir / f"eval_{i:02d}.mp4").exists()
        ]
        if eval_manifest:
            eval_items = prepare_cached_dataset(
                pipeline, eval_manifest, cache_dir=args.eval_dir / "cache", sp=sp, token_to_id=token_to_id
            )

    # Upweight silent_webcam clips if requested
    train_pool = list(dataset)
    if args.silent_repeat > 1:
        silent_only = [it for it in dataset if it[3] == "silent_webcam"]
        for _ in range(args.silent_repeat - 1):
            train_pool.extend(silent_only)

    device = torch.device(args.device)
    e2e.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in e2e.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )

    print(
        f"\nStarting LoRA training on {device} "
        f"({len(train_pool)} samples/epoch x {args.epochs} epochs, augment={args.augment})..."
    )
    t_train0 = time.perf_counter()
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        e2e.train()
        # Keep ALL BatchNorm layers (3D-ResNet frontend + Conformer ConvModules) in eval mode
        # so batch-size-1 gradient accumulation never corrupts running mean/variance stats.
        for mod in e2e.modules():
            if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                mod.eval()
        random.shuffle(train_pool)

        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        for step, (vid, tids, _, _) in enumerate(train_pool, start=1):
            v_in = augment_video(vid, speed_perturb=args.speed_perturb) if args.augment else vid
            loss = compute_avsr_loss(e2e, v_in, tids, device=device) / args.grad_accum
            loss.backward()
            epoch_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_pool):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in e2e.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        avg_loss = epoch_loss / len(train_pool)
        lr_now = scheduler.get_last_lr()[0]

        val_msg = ""
        if eval_items:
            e2e.eval()
            with torch.no_grad():
                v_losses = [
                    float(compute_avsr_loss(e2e, ev_v, ev_t, device=device).item())
                    for ev_v, ev_t, _, _ in eval_items
                ]
            val_loss = sum(v_losses) / len(v_losses)
            val_msg = f" | val_loss={val_loss:.4f}"
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_no_improve = 0
                save_lora(
                    e2e,
                    args.adapter_out,
                    meta={
                        "rank": args.rank,
                        "epoch": epoch,
                        "val_loss": val_loss,
                        "num_clips": len(dataset),
                    },
                )
                val_msg += " *best*"
            else:
                epochs_no_improve += 1

        print(f"  Epoch {epoch:2d}/{args.epochs} | train_loss={avg_loss:.4f}{val_msg} | lr={lr_now:.2e}")
        if args.patience > 0 and eval_items and epochs_no_improve >= args.patience:
            print(f"  Early stopping triggered after {args.patience} epochs without val_loss improvement.")
            break

    print(f"Training finished in {time.perf_counter() - t_train0:.1f}s!")
    e2e.to("cpu").eval()
    if best_epoch > 0:
        print(f"Loading best checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.4f})...")
        load_lora(e2e, args.adapter_out)
    else:
        save_lora(
            e2e,
            args.adapter_out,
            meta={"rank": args.rank, "epochs": args.epochs, "num_clips": len(dataset)},
        )
    print(f"Saved LoRA adapter -> {args.adapter_out} ({args.adapter_out.stat().st_size / 1e6:.2f} MB)")

    if args.eval_dir.exists() and list(args.eval_dir.glob("eval_*.mp4")):
        evaluate_clips(pipeline, args.eval_script, args.eval_dir, "AFTER-LoRA SILENT EVAL")


if __name__ == "__main__":
    main()

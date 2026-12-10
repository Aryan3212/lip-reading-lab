"""Systematic LoRA rank & epoch sweep (rank=4, 8, 16; 28 epochs each) with decode evaluation."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from eval_baseline import load_eval_sentences, word_error_rate
from lora import inject_lora, load_lora
from pipelines.pipeline import InferencePipeline

CONFIGS = [
    {
        "name": "r4_ep28",
        "rank": 4,
        "dropout": 0.10,
        "weight_decay": 0.02,
        "lr": 2.0e-4,
        "epochs": 28,
        "patience": 6,
        "adapter": "lora_sweep_r4.pt",
    },
    {
        "name": "r8_ep28",
        "rank": 8,
        "dropout": 0.10,
        "weight_decay": 0.02,
        "lr": 2.0e-4,
        "epochs": 28,
        "patience": 6,
        "adapter": "lora_sweep_r8.pt",
    },
    {
        "name": "r16_ep28",
        "rank": 16,
        "dropout": 0.15,
        "weight_decay": 0.03,
        "lr": 1.5e-4,
        "epochs": 28,
        "patience": 6,
        "adapter": "lora_sweep_r16.pt",
    },
]

DECODE_SETTINGS = [
    (0.1, 0.3),
    (0.3, 0.2),
    (0.4, 0.2),
    (0.5, 0.1),
]


def eval_adapter(adapter_path: Path, rank: int, dropout: float) -> list[dict]:
    sents = load_eval_sentences(Path("eval_script.txt"))[:3]
    clips = [Path(f"eval_clips/eval_{i:02d}.mp4") for i in range(1, 4)]
    base_cfg = Path("configs/LRS3_V_WER19.1.ini").read_text()
    rows = []

    for ctc_w, lm_w in DECODE_SETTINGS:
        cfg_txt = base_cfg.replace("ctc_weight=0.1", f"ctc_weight={ctc_w}").replace(
            "lm_weight=0.3", f"lm_weight={lm_w}"
        )
        tmp = Path("configs/tmp_sweep_dec.ini")
        tmp.write_text(cfg_txt)
        pipe = InferencePipeline(str(tmp), detector="mediapipe", face_track=True, device="cpu")
        inject_lora(pipe.model.model, rank=rank, alpha=rank * 2.0, dropout=dropout)
        meta = load_lora(pipe.model.model, adapter_path)
        pipe.model.model.eval()

        te, tw = 0, 0
        per_clip = []
        for ref, c in zip(sents, clips):
            hyp = pipe(str(c))
            e, n = word_error_rate(ref, hyp)
            te += e
            tw += n
            per_clip.append({"wer": round(100.0 * e / n, 1), "hyp": hyp})
        tmp.unlink(missing_ok=True)
        rows.append(
            {
                "ctc_weight": ctc_w,
                "lm_weight": lm_w,
                "overall_wer": round(100.0 * te / tw, 1),
                "errors": f"{te}/{tw}",
                "best_epoch": meta.get("epoch"),
                "best_val_loss": round(float(meta.get("val_loss", 0.0)), 4),
                "clips": per_clip,
            }
        )
    return rows


def main() -> None:
    summary = []
    t_all = time.perf_counter()

    for cfg in CONFIGS:
        print(f"\n==================== SWEEP: {cfg['name']} ====================", flush=True)
        cmd = [
            sys.executable,
            "train_lora.py",
            "--train-dir",
            "train_clips_combined",
            "--rank",
            str(cfg["rank"]),
            "--dropout",
            str(cfg["dropout"]),
            "--weight-decay",
            str(cfg["weight_decay"]),
            "--lr",
            str(cfg["lr"]),
            "--epochs",
            str(cfg["epochs"]),
            "--patience",
            str(cfg["patience"]),
            "--grad-accum",
            "4",
            "--augment",
            "--silent-repeat",
            "2",
            "--adapter-out",
            cfg["adapter"],
            "--device",
            "mps",
        ]
        subprocess.run(cmd, check=True)
        eval_rows = eval_adapter(Path(cfg["adapter"]), rank=cfg["rank"], dropout=cfg["dropout"])
        best_row = min(eval_rows, key=lambda r: r["overall_wer"])
        print(
            f"\n[{cfg['name']}] Best WER: {best_row['overall_wer']}% "
            f"(ctc={best_row['ctc_weight']}, lm={best_row['lm_weight']}, "
            f"val_loss={best_row['best_val_loss']}, epoch={best_row['best_epoch']})",
            flush=True,
        )
        summary.append({"config": cfg, "evals": eval_rows, "best": best_row})

    out_json = Path("sweep_results.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSweep complete in {(time.perf_counter() - t_all)/60:.1f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

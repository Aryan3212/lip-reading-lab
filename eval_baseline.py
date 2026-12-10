"""Interactive silent-mouthing evaluation runner for Auto-AVSR baseline."""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from baseline import _open_working_camera
from lora import inject_lora, load_lora
from pipelines.pipeline import InferencePipeline


def load_eval_sentences(path: Path) -> list[str]:
    sentences: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip leading "1. " numbering
        cleaned = re.sub(r"^\d+\.\s*", "", line).strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def normalize_text(text: str) -> list[str]:
    text = re.sub(r"[^a-zA-Z0-9'\s]", " ", text.lower())
    return [w for w in text.split() if w]


def word_error_rate(ref: str, hyp: str) -> tuple[int, int]:
    """Return (edit_distance, ref_word_count)."""
    r = normalize_text(ref)
    h = normalize_text(hyp)
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)], len(r)


def wrap_text(text: str, max_chars: int = 44) -> list[str]:
    words = text.split()
    lines, cur = [], []
    for w in words:
        if cur and len(" ".join(cur + [w])) > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return lines


def record_eval_clips(
    sentences: list[str],
    out_dir: Path,
    fps: int = 25,
    camera_idx: int | None = None,
    resume: bool = False,
) -> list[tuple[str, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    recorded: list[tuple[str, Path]] = []
    todo: list[tuple[int, str, Path]] = []

    for idx, sentence in enumerate(sentences, start=1):
        clip_path = out_dir / f"eval_{idx:02d}.mp4"
        if resume and clip_path.exists() and clip_path.stat().st_size > 1000:
            recorded.append((sentence, clip_path))
        else:
            todo.append((idx, sentence, clip_path))

    if not todo:
        print(f"All {len(recorded)} clips already recorded in {out_dir}.")
        return recorded

    cap, first_frame, _ = _open_working_camera(camera_idx, fps=fps)
    height, width = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for idx, sentence, clip_path in todo:
        writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (width, height))
        recording = False
        captured: list[tuple[float, np.ndarray]] = []
        t_rec_start = 0.0
        lines = wrap_text(sentence, max_chars=42)

        print(f"\n[{idx}/{len(sentences)}] {sentence}")
        print("  Press SPACE to start silent mouthing, SPACE again to stop (S=skip, Q=quit).")

        skipped = False
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            now = time.perf_counter()
            if recording:
                captured.append((now - t_rec_start, frame.copy()))

            disp = cv2.flip(frame, 1)
            # Dark banner at top so you can read the sentence while looking at the webcam
            overlay = disp.copy()
            banner_h = 52 + 28 * len(lines)
            cv2.rectangle(overlay, (0, 0), (width, banner_h), (15, 15, 15), -1)
            cv2.addWeighted(overlay, 0.72, disp, 0.28, 0, disp)

            elapsed_rec = (now - t_rec_start) if recording else 0.0
            status = (
                f"REC [{idx}/{len(sentences)}] ({elapsed_rec:.1f}s) - SPACE to stop"
                if recording
                else f"READY [{idx}/{len(sentences)}] - Press SPACE to mouth silently"
            )
            color = (60, 60, 255) if recording else (80, 230, 120)
            cv2.putText(disp, status, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
            for li, line in enumerate(lines):
                cv2.putText(
                    disp,
                    line,
                    (16, 60 + li * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Silent Lip-Reading Eval", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                if not recording:
                    recording = True
                    captured.clear()
                    t_rec_start = time.perf_counter()
                    print("  -> RECORDING...")
                else:
                    total_dur = max(time.perf_counter() - t_rec_start, 0.1)
                    raw_fps = len(captured) / total_dur
                    # Resample captured frames to exact 1.0x wall-clock speed at `fps` (25 fps)
                    n_out = max(1, int(round(total_dur * fps)))
                    times = np.array([t for t, _ in captured], dtype=np.float64)
                    for k in range(n_out):
                        target_t = k / fps
                        nearest = int(np.searchsorted(times, target_t, side="left"))
                        nearest = min(nearest, len(captured) - 1)
                        writer.write(captured[nearest][1])
                    frames = n_out
                    print(
                        f"  -> Saved {frames} frames ({total_dur:.1f}s @ 25fps; raw cam {raw_fps:.1f}fps)"
                    )
                    break
            elif key == ord("s"):
                skipped = True
                print("  -> Skipped.")
                break
            elif key == ord("q"):
                writer.release()
                cap.release()
                cv2.destroyAllWindows()
                sys.exit(0)

        writer.release()
        if not skipped and frames > 0:
            recorded.append((sentence, clip_path))
        elif clip_path.exists():
            clip_path.unlink()

    cap.release()
    cv2.destroyAllWindows()
    recorded.sort(key=lambda item: item[1].name)
    return recorded


def _score_pipeline(pipeline: InferencePipeline, recorded: list[tuple[str, Path]], label: str) -> float:
    total_edits = 0
    total_words = 0
    print(f"\n================= {label} =================")
    for idx, (ref, clip_path) in enumerate(recorded, start=1):
        t0 = time.perf_counter()
        hyp = pipeline(str(clip_path))
        dt = time.perf_counter() - t0
        edits, n_words = word_error_rate(ref, hyp)
        total_edits += edits
        total_words += n_words
        wer = 100.0 * edits / max(n_words, 1)
        print(f"\n[{idx:02d}] ({dt:.1f}s) WER: {wer:5.1f}%")
        print(f"  REF: {ref}")
        print(f"  HYP: {hyp}")
    overall = 100.0 * total_edits / max(total_words, 1)
    print("\n===========================================================")
    print(f"{label} OVERALL WER: {overall:.1f}% ({total_edits}/{total_words} word errors)")
    print("===========================================================")
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description="Record & evaluate silent lip-reading baseline / LoRA")
    parser.add_argument("--script", type=Path, default=Path("eval_script.txt"))
    parser.add_argument("--count", type=int, default=10, help="How many sentences to test (default: 10)")
    parser.add_argument("--out-dir", type=Path, default=Path("eval_clips"))
    parser.add_argument("--resume", action="store_true", help="Keep existing clips and record only missing ones")
    parser.add_argument("--lora", type=Path, default=None, help="Optional LoRA adapter checkpoint to evaluate")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--lm-weight", type=float, default=0.2)
    parser.add_argument("--compare-base", action="store_true", help="Also score untouched base model for comparison")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--config", type=Path, default=Path("configs/LRS3_V_WER19.1.ini"))
    args = parser.parse_args()

    sentences = load_eval_sentences(args.script)[: args.count]
    recorded = record_eval_clips(
        sentences, out_dir=args.out_dir, camera_idx=args.camera, resume=args.resume
    )
    if not recorded:
        print("No clips recorded.")
        return

    cfg_txt = (
        args.config.read_text(encoding="utf-8")
        .replace("ctc_weight=0.1", f"ctc_weight={args.ctc_weight}")
        .replace("lm_weight=0.3", f"lm_weight={args.lm_weight}")
    )
    tmp_cfg = Path("configs/tmp_eval_run.ini")
    tmp_cfg.write_text(cfg_txt, encoding="utf-8")

    try:
        if args.compare_base or args.lora is None:
            print(f"\nLoading Base Auto-AVSR (ctc={args.ctc_weight}, lm={args.lm_weight})...")
            base_pipe = InferencePipeline(
                str(tmp_cfg), detector="mediapipe", face_track=True, device=args.device
            )
            _score_pipeline(base_pipe, recorded, "BASE AUTO-AVSR SILENT EVAL")

        if args.lora is not None:
            print(f"\nLoading LoRA Auto-AVSR ({args.lora.name}, ctc={args.ctc_weight}, lm={args.lm_weight})...")
            lora_pipe = InferencePipeline(
                str(tmp_cfg), detector="mediapipe", face_track=True, device=args.device
            )
            inject_lora(lora_pipe.model.model, rank=args.rank, alpha=args.rank * 2.0, dropout=0.1)
            load_lora(lora_pipe.model.model, args.lora)
            lora_pipe.model.model.eval()
            _score_pipeline(lora_pipe, recorded, f"LoRA ({args.lora.name}) SILENT EVAL")
    finally:
        tmp_cfg.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

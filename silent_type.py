"""Live webcam silent-typing prototype powered by personalized Auto-AVSR + LoRA."""

from __future__ import annotations

import argparse
import queue
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from baseline import _open_working_camera
from lora import inject_lora, load_lora
from pipelines.pipeline import InferencePipeline


def _type_into_active_app(text: str) -> None:
    """Type text into the currently focused macOS window via System Events (no extra deps)."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    script = f'tell application "System Events" to keystroke "{escaped} "'
    res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print(
            "[type warning] macOS blocked keystroke. Grant Accessibility permission to your "
            "terminal in System Settings -> Privacy & Security -> Accessibility."
        )


def _copy_to_clipboard(text: str) -> None:
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=False)


def _format_sentence(raw: str) -> str:
    txt = " ".join(raw.strip().split())
    if not txt:
        return ""
    # Convert Auto-AVSR ALL-CAPS into natural sentence case
    lower = txt.lower()
    lower = lower[0].upper() + lower[1:]
    # Capitalize standalone "I" and "I'm" / "I'll" / "I'd" / "I've"
    words = []
    for w in lower.split():
        if w == "i" or w.startswith("i'"):
            w = "I" + w[1:]
        words.append(w)
    return " ".join(words)


def _write_25fps_clip(captured: list[tuple[float, np.ndarray]], out_path: Path, fps: int = 25) -> float:
    """Resample timestamped frames to exact 1.0x wall-clock speed at 25 fps."""
    if not captured:
        return 0.0
    t0 = captured[0][0]
    times = np.array([t - t0 for t, _ in captured], dtype=np.float64)
    total_dur = max(float(times[-1]), 1.0 / fps)
    n_out = max(1, int(round(total_dur * fps)))

    h, w = captured[0][1].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for k in range(n_out):
        target_t = k / fps
        idx = min(int(np.searchsorted(times, target_t, side="left")), len(captured) - 1)
        writer.write(captured[idx][1])
    writer.release()
    return total_dur


def _compute_mouth_motion(prev_gray: np.ndarray | None, curr_gray: np.ndarray) -> float:
    """Fast optical-diff motion energy in the central face/mouth ROI."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 0.0
    h, w = curr_gray.shape[:2]
    # Center-lower face region where the mouth typically sits in a frontal webcam view
    roi_prev = prev_gray[int(h * 0.35) : int(h * 0.85), int(w * 0.30) : int(w * 0.70)]
    roi_curr = curr_gray[int(h * 0.35) : int(h * 0.85), int(w * 0.30) : int(w * 0.70)]
    diff = cv2.absdiff(roi_curr, roi_prev)
    return float(np.mean(diff))


def load_personalized_pipeline(
    adapter_path: Path,
    rank: int,
    ctc_weight: float,
    lm_weight: float,
    beam_size: int,
    config_path: Path,
) -> InferencePipeline:
    cfg_txt = (
        config_path.read_text(encoding="utf-8")
        .replace("ctc_weight=0.1", f"ctc_weight={ctc_weight}")
        .replace("lm_weight=0.3", f"lm_weight={lm_weight}")
        .replace("beam_size=40", f"beam_size={beam_size}")
    )
    tmp_cfg = Path("configs/tmp_live_silent.ini")
    tmp_cfg.write_text(cfg_txt, encoding="utf-8")
    try:
        pipe = InferencePipeline(str(tmp_cfg), detector="mediapipe", face_track=True, device="cpu")
    finally:
        tmp_cfg.unlink(missing_ok=True)

    if adapter_path.exists():
        inject_lora(pipe.model.model, rank=rank, alpha=rank * 2.0, dropout=0.0)
        load_lora(pipe.model.model, adapter_path)
        pipe.model.model.eval()
        print(f"Loaded personalized LoRA adapter: {adapter_path.name} (rank={rank})")
    else:
        print(f"[warning] Adapter not found at {adapter_path}; running base model.")
    return pipe


def main() -> None:
    parser = argparse.ArgumentParser(description="Live silent webcam typing prototype")
    parser.add_argument("--lora", type=Path, default=Path("lora_sweep_r8.pt"))
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--lm-weight", type=float, default=0.2)
    parser.add_argument("--beam-size", type=int, default=12, help="Beam size (12=fast, 40=max accuracy)")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-detect lip motion (Visual VAD) instead of SPACE push-to-mouth",
    )
    parser.add_argument(
        "--motion-thresh",
        type=float,
        default=3.2,
        help="Lip-motion threshold for --auto mode (default: 3.2)",
    )
    parser.add_argument(
        "--silence-sec",
        type=float,
        default=0.85,
        help="Seconds of stillness to finish an utterance in --auto mode",
    )
    parser.add_argument(
        "--type",
        dest="type_os",
        action="store_true",
        help="Type decoded text directly into your active macOS app via System Events",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy each decoded phrase to the macOS clipboard (pbcopy)",
    )
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/LRS3_V_WER19.1.ini"))
    args = parser.parse_args()

    print("Loading personalized Auto-AVSR + LoRA model...")
    t0 = time.perf_counter()
    pipeline = load_personalized_pipeline(
        adapter_path=args.lora,
        rank=args.rank,
        ctc_weight=args.ctc_weight,
        lm_weight=args.lm_weight,
        beam_size=args.beam_size,
        config_path=args.config,
    )
    print(f"Ready in {time.perf_counter() - t0:.1f}s!")

    job_queue: queue.Queue[list[tuple[float, np.ndarray]] | None] = queue.Queue()
    transcript_history: deque[str] = deque(maxlen=4)
    state = {"decoding": False, "last_latency": 0.0}
    lock = threading.Lock()

    def worker() -> None:
        with tempfile.TemporaryDirectory(prefix="silent_type_") as tmpdir:
            clip_idx = 0
            while True:
                frames_batch = job_queue.get()
                if frames_batch is None:
                    break
                clip_idx += 1
                with lock:
                    state["decoding"] = True
                clip_path = Path(tmpdir) / f"utt_{clip_idx:04d}.mp4"
                dur = _write_25fps_clip(frames_batch, clip_path, fps=25)
                if dur < 0.6:
                    with lock:
                        state["decoding"] = False
                    continue

                t_dec = time.perf_counter()
                try:
                    raw = pipeline(str(clip_path))
                    text = _format_sentence(raw)
                except Exception as exc:
                    text = ""
                    print(f"[decode skipped] {exc}")
                dt = time.perf_counter() - t_dec

                with lock:
                    state["decoding"] = False
                    state["last_latency"] = dt
                    if text:
                        transcript_history.append(text)

                if text:
                    print(f"\n>>> {text}   [{dur:.1f}s clip -> decoded in {dt:.1f}s]", flush=True)
                    if args.copy:
                        _copy_to_clipboard(text)
                    if args.type_os:
                        _type_into_active_app(text)

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    cap, first_frame, _ = _open_working_camera(args.camera, fps=25)
    h, w = first_frame.shape[:2]

    mode_str = "AUTO (lip-motion)" if args.auto else "PUSH-TO-MOUTH (SPACE)"
    print(f"\nLive Silent Typing started! Mode: {mode_str}")
    print("Controls: SPACE = start/stop phrase | C = clear display | Q = quit\n")

    recording = False
    captured: list[tuple[float, np.ndarray]] = []
    pre_buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=10)  # ~0.33s lead-in
    prev_gray: np.ndarray | None = None
    last_motion_t = 0.0
    rec_start_t = 0.0
    smooth_motion = 0.0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.005)
            continue

        now = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion = _compute_mouth_motion(prev_gray, gray)
        prev_gray = gray
        smooth_motion = 0.7 * smooth_motion + 0.3 * motion

        if args.auto:
            if not recording:
                pre_buffer.append((now, frame.copy()))
                if smooth_motion >= args.motion_thresh:
                    recording = True
                    rec_start_t = now
                    last_motion_t = now
                    captured = list(pre_buffer)
            else:
                captured.append((now, frame.copy()))
                if smooth_motion >= args.motion_thresh * 0.75:
                    last_motion_t = now
                dur = now - rec_start_t
                if (now - last_motion_t >= args.silence_sec and dur >= 0.8) or dur >= 8.0:
                    recording = False
                    job_queue.put(captured)
                    captured = []
                    pre_buffer.clear()
        else:
            if recording:
                captured.append((now, frame.copy()))

        # Draw clean live HUD
        disp = cv2.flip(frame, 1)
        with lock:
            is_dec = state["decoding"]
            hist = list(transcript_history)
            lat = state["last_latency"]

        # Top status bar
        top_ov = disp.copy()
        cv2.rectangle(top_ov, (0, 0), (w, 46), (18, 18, 18), -1)
        cv2.addWeighted(top_ov, 0.75, disp, 0.25, 0, disp)

        if recording:
            dot_col = (50, 60, 255)
            status = f"MOUTHING ({now - rec_start_t:.1f}s) - SPACE to send"
        elif is_dec:
            dot_col = (0, 200, 255)
            status = "DECODING SILENT SPEECH..."
        else:
            dot_col = (80, 230, 120)
            status = (
                f"LISTENING (motion {smooth_motion:.1f}/{args.motion_thresh:.1f})"
                if args.auto
                else f"READY (SPACE to mouth, Q to quit)  [last: {lat:.1f}s]"
            )
        cv2.circle(disp, (20, 23), 8, dot_col, -1)
        cv2.putText(disp, status, (38, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Bottom live transcript box (word-wrapped, stack order: newest on top)
        if hist:
            wrapped_lines: list[tuple[str, tuple[int, int, int]]] = []
            for h_idx, entry in enumerate(reversed(hist)):
                col = (255, 255, 255) if h_idx == 0 else (175, 175, 175)
                words = entry.split()
                cur: list[str] = []
                for w_tok in words:
                    if cur and len(" ".join(cur + [w_tok])) > 48:
                        wrapped_lines.append((" ".join(cur), col))
                        cur = [w_tok]
                    else:
                        cur.append(w_tok)
                if cur:
                    wrapped_lines.append((" ".join(cur), col))
            wrapped_lines = wrapped_lines[:6]
            line_h = 26
            box_h = 18 + line_h * len(wrapped_lines)
            bot_ov = disp.copy()
            cv2.rectangle(bot_ov, (0, h - box_h), (w, h), (15, 15, 15), -1)
            cv2.addWeighted(bot_ov, 0.78, disp, 0.22, 0, disp)
            for idx, (line, col) in enumerate(wrapped_lines):
                y = h - box_h + 24 + idx * line_h
                cv2.putText(disp, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2)

        cv2.imshow("Silent Webcam Typing (Auto-AVSR + LoRA)", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if not recording:
                recording = True
                rec_start_t = now
                last_motion_t = now
                captured = []
            else:
                recording = False
                if captured:
                    job_queue.put(captured)
                    captured = []
        elif key == ord("c"):
            with lock:
                transcript_history.clear()
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    job_queue.put(None)
    worker_thread.join(timeout=5.0)


if __name__ == "__main__":
    main()

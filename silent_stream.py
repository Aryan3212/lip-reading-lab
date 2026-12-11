"""Real-time streaming silent lip-reading on Apple Silicon M1 GPU (MPS) + LoRA.

- Live draft words update every ~0.35s AS YOU MOUTH via M1 GPU encoder + CTC greedy (~200 ms).
- When you finish a phrase (SPACE or stillness pause in --auto mode), commits the polished
  final sentence using beam_size=12 + LM (reusing the M1 GPU encoder features!).
"""

from __future__ import annotations

import argparse
import queue
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from baseline import _open_working_camera
from espnet.asr.asr_utils import add_results_to_json
from silent_type import (
    _compute_mouth_motion,
    _copy_to_clipboard,
    _format_sentence,
    _type_into_active_app,
    load_personalized_pipeline,
)


class LiveMouthTracker:
    """Runs MediaPipe face landmark detection live per frame (~4 ms/frame on M1)."""

    def __init__(self, pipeline) -> None:
        self.det = pipeline.landmarks_detector
        self.video_process = pipeline.dataloader.video_process
        self.video_transform = pipeline.dataloader.video_transform

    def detect_frame(self, rgb_frame: np.ndarray) -> np.ndarray | None:
        lm = self.det.detect([rgb_frame], self.det.short_range_detector)[0]
        if lm is None:
            lm = self.det.detect([rgb_frame], self.det.full_range_detector)[0]
        return lm

    def build_tensor(
        self, rgb_frames: list[np.ndarray], landmarks: list[np.ndarray | None]
    ) -> torch.Tensor | None:
        if len(rgb_frames) < 10:
            return None
        if not any(lm is not None for lm in landmarks):
            return None
        video_np = np.stack(rgb_frames, axis=0)
        cropped = self.video_process(video_np, list(landmarks))
        if cropped is None or len(cropped) < 8:
            return None
        return self.video_transform(torch.tensor(cropped))


def resample_to_25fps(
    items: list[tuple[float, np.ndarray, np.ndarray | None]], fps: int = 25
) -> tuple[list[np.ndarray], list[np.ndarray | None], float]:
    """Resample timestamped (t, rgb, landmark) tuples to exact 1.0x wall-clock speed @ 25 fps."""
    if not items:
        return [], [], 0.0
    t0 = items[0][0]
    times = np.array([it[0] - t0 for it in items], dtype=np.float64)
    total_dur = max(float(times[-1]), 1.0 / fps)
    n_out = max(1, int(round(total_dur * fps)))

    out_rgb: list[np.ndarray] = []
    out_lm: list[np.ndarray | None] = []
    for k in range(n_out):
        target_t = k / fps
        idx = min(int(np.searchsorted(times, target_t, side="left")), len(items) - 1)
        out_rgb.append(items[idx][1])
        out_lm.append(items[idx][2])
    return out_rgb, out_lm, total_dur


def _wrap_hud_lines(text: str, max_chars: int = 50) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    for w in words:
        if cur and len(" ".join(cur + [w])) > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return lines or [""]


def trim_to_active_motion(
    items: list[tuple[float, np.ndarray, np.ndarray | None, float]],
    thresh: float,
    pad_sec: float = 0.30,
) -> list[tuple[float, np.ndarray, np.ndarray | None]]:
    """Trim leading and trailing motionless frames so beam search cannot hallucinate in silence."""
    if not items:
        return []
    active_idxs = [i for i, it in enumerate(items) if it[3] >= thresh]
    if not active_idxs:
        return []
    t_start = items[active_idxs[0]][0] - pad_sec
    t_end = items[active_idxs[-1]][0] + pad_sec
    return [(t, rgb, lm) for (t, rgb, lm, _m) in items if t_start <= t <= t_end]


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time streaming silent lip-reading (M1 GPU)")
    parser.add_argument("--lora", type=Path, default=Path("lora_speed_r8.pt"))
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--lm-weight", type=float, default=0.2)
    parser.add_argument("--beam-size", type=int, default=6, help="Beam size (6=real-time, 12=higher accuracy)")
    parser.add_argument(
        "--ctc-only",
        action="store_true",
        help="Commit directly from fast M1 GPU CTC greedy (~0.2s, skips CPU beam polishing)",
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Run local MLX Qwen2.5-3B-4bit viseme polish on committed text",
    )
    parser.add_argument("--stream-interval", type=float, default=0.35, help="Seconds between live draft updates")
    parser.add_argument(
        "--chunk-sec",
        type=float,
        default=5.0,
        help="Auto-commit & reset live buffer every N seconds during continuous mouthing (0=off)",
    )
    parser.add_argument("--auto", action="store_true", help="Hands-free lip-motion auto segmentation")
    parser.add_argument("--motion-thresh", type=float, default=3.2)
    parser.add_argument("--silence-sec", type=float, default=0.9)
    parser.add_argument("--type", dest="type_os", action="store_true", help="Type committed text into active macOS app")
    parser.add_argument("--copy", action="store_true", help="Copy committed text to clipboard")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/LRS3_V_WER19.1.ini"))
    args = parser.parse_args()

    print("Loading personalized Auto-AVSR + LoRA (encoder on M1 GPU, beam decoder on CPU)...")
    t0 = time.perf_counter()
    pipeline = load_personalized_pipeline(
        adapter_path=args.lora,
        rank=args.rank,
        ctc_weight=args.ctc_weight,
        lm_weight=args.lm_weight,
        beam_size=args.beam_size,
        config_path=args.config,
    )
    e2e = pipeline.model.model
    token_list = pipeline.model.token_list
    beam_search = pipeline.model.beam_search

    mps_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # Keep heavy Conformer encoder permanently on M1 GPU (~150-200 ms per chunk)
    e2e.encoder.to(mps_dev).eval()
    # Keep tiny CTC head, decoder, and beam_search permanently on CPU (no device ping-pong, no lock contention!)
    e2e.ctc.to("cpu").eval()
    e2e.decoder.to("cpu").eval()
    beam_search.to("cpu").eval()

    tracker = LiveMouthTracker(pipeline)
    polisher = None
    if args.llm:
        from llm_polish import MlxLipPolisher

        print("Loading local MLX LLM polisher (Qwen2.5-3B-Instruct-4bit)...")
        polisher = MlxLipPolisher()
    gpu_lock = threading.Lock()
    beam_lock = threading.Lock()
    print(f"Ready in {time.perf_counter() - t0:.1f}s! (Live encoder device: {mps_dev})")

    def encode_and_ctc_greedy(vid_tensor: torch.Tensor) -> tuple[torch.Tensor, str, float]:
        t_s = time.perf_counter()
        with gpu_lock, torch.no_grad():
            x = vid_tensor.unsqueeze(0).to(mps_dev)
            enc_out, _ = e2e.encoder(x, None)  # [1, T, D]
            enc_cpu = enc_out.squeeze(0).cpu()
            if mps_dev.type == "mps":
                torch.mps.synchronize()
        with torch.no_grad():
            logits = e2e.ctc.ctc_lo(enc_cpu)  # [T, V] (<2 ms on CPU)
            ids = torch.argmax(logits, dim=-1).tolist()
        toks, prev = [], -1
        for i in ids:
            if i != prev and i != 0:
                toks.append(token_list[i])
            prev = i
        raw = "".join(toks).replace("▁", " ").strip()
        return enc_cpu, _format_sentence(raw), (time.perf_counter() - t_s) * 1000.0

    def finalize_beam(enc_cpu: torch.Tensor) -> str:
        with beam_lock, torch.no_grad():
            nbest = beam_search(enc_cpu)
        hyps = [h.asdict() for h in nbest[: min(len(nbest), 1)]]
        raw = add_results_to_json(hyps, token_list).replace("▁", " ").replace("<eos>", "").strip()
        return _format_sentence(raw)

    # Shared UI state
    ui_lock = threading.Lock()
    state = {
        "draft": "",
        "draft_ms": 0.0,
        "finalizing": False,
        "history": deque(maxlen=4),
    }

    # Latest-only draft slot (never builds a backlog!)
    draft_slot: dict[str, list[tuple[float, np.ndarray, np.ndarray | None, float]] | None] = {"items": None}
    draft_event = threading.Event()
    commit_queue: queue.Queue[list[tuple[float, np.ndarray, np.ndarray | None, float]] | None] = queue.Queue()
    stop_flag = threading.Event()

    def draft_worker() -> None:
        while not stop_flag.is_set():
            draft_event.wait(timeout=0.1)
            draft_event.clear()
            with ui_lock:
                raw_items = draft_slot["items"]
                draft_slot["items"] = None
            if not raw_items:
                continue
            items = [(t, rgb, lm) for (t, rgb, lm, _m) in raw_items]
            rgb_list, lm_list, dur = resample_to_25fps(items, fps=25)
            if dur < 0.4:
                continue
            vid = tracker.build_tensor(rgb_list, lm_list)
            if vid is None:
                continue
            try:
                _, draft_txt, ms = encode_and_ctc_greedy(vid)
                with ui_lock:
                    state["draft"] = draft_txt
                    state["draft_ms"] = ms
            except Exception:
                pass

    def commit_worker() -> None:
        while True:
            raw_items = commit_queue.get()
            if raw_items is None:
                break
            with ui_lock:
                state["finalizing"] = True
            items = trim_to_active_motion(raw_items, thresh=args.motion_thresh * 0.75, pad_sec=0.30)
            rgb_list, lm_list, dur = resample_to_25fps(items, fps=25)
            vid = tracker.build_tensor(rgb_list, lm_list) if dur >= 0.4 else None
            if vid is None:
                with ui_lock:
                    state["finalizing"] = False
                    state["draft"] = ""
                continue
            t_f = time.perf_counter()
            try:
                enc_cpu, draft_txt, _ = encode_and_ctc_greedy(vid)
                if args.ctc_only or not draft_txt:
                    final_txt = draft_txt
                else:
                    beam_txt = finalize_beam(enc_cpu)
                    # Anti-hallucination guard: reject beam if it invents far more words than CTC
                    n_ctc = len(draft_txt.split())
                    n_beam = len(beam_txt.split())
                    if not beam_txt or (n_ctc > 0 and n_beam > max(n_ctc + 3, int(n_ctc * 1.8))):
                        final_txt = draft_txt
                    else:
                        final_txt = beam_txt
                if polisher is not None and final_txt:
                    polished, _ = polisher.polish([final_txt])
                    if polished:
                        final_txt = polished
            except Exception as exc:
                final_txt = ""
                print(f"[commit error] {exc}")
            dt = time.perf_counter() - t_f
            with ui_lock:
                state["finalizing"] = False
                state["draft"] = ""
                if final_txt:
                    state["history"].append(final_txt)
            if final_txt:
                print(f"\n>>> {final_txt}   [{dur:.1f}s -> polished in {dt:.1f}s]", flush=True)
                if args.copy:
                    _copy_to_clipboard(final_txt)
                if args.type_os:
                    _type_into_active_app(final_txt)

    t_draft = threading.Thread(target=draft_worker, daemon=True)
    t_commit = threading.Thread(target=commit_worker, daemon=True)
    t_draft.start()
    t_commit.start()

    cap, first_frame, _ = _open_working_camera(args.camera, fps=25)
    h, w = first_frame.shape[:2]

    mode_str = "AUTO (lip-motion)" if args.auto else "PUSH-TO-MOUTH (SPACE)"
    print(f"\nReal-Time Streaming Silent Typing active! Mode: {mode_str}")
    print("Controls: SPACE = start/commit phrase | C = clear | Q = quit\n")

    recording = False
    captured: list[tuple[float, np.ndarray, np.ndarray | None, float]] = []
    active_frames = 0
    pre_buf: deque[tuple[float, np.ndarray, np.ndarray | None, float]] = deque(maxlen=8)
    prev_gray: np.ndarray | None = None
    smooth_motion = 0.0
    rec_start_t = 0.0
    last_motion_t = 0.0
    last_draft_t = 0.0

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
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                lm = tracker.detect_frame(rgb)
                pre_buf.append((now, rgb, lm, smooth_motion))
                if smooth_motion >= args.motion_thresh:
                    recording = True
                    rec_start_t = now
                    last_motion_t = now
                    last_draft_t = now
                    captured = list(pre_buf)
                    active_frames = 1
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                lm = tracker.detect_frame(rgb)
                captured.append((now, rgb, lm, smooth_motion))
                if smooth_motion >= args.motion_thresh * 0.75:
                    last_motion_t = now
                    active_frames += 1
                if now - last_draft_t >= args.stream_interval:
                    last_draft_t = now
                    if active_frames >= 5:
                        with ui_lock:
                            draft_slot["items"] = list(captured)
                        draft_event.set()
                dur = now - rec_start_t
                max_auto_dur = args.chunk_sec if args.chunk_sec > 0 else 9.0
                if (now - last_motion_t >= args.silence_sec and dur >= 0.8) or dur >= max_auto_dur:
                    recording = False
                    with ui_lock:
                        has_words = bool(state["draft"].strip())
                        state["draft"] = ""
                    if has_words and active_frames >= 6:
                        commit_queue.put(captured)
                    captured = []
                    active_frames = 0
                    pre_buf.clear()
        else:
            if recording:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                lm = tracker.detect_frame(rgb)
                captured.append((now, rgb, lm, smooth_motion))
                if smooth_motion >= args.motion_thresh * 0.75:
                    last_motion_t = now
                    active_frames += 1
                if now - last_draft_t >= args.stream_interval:
                    last_draft_t = now
                    if active_frames >= 5:
                        with ui_lock:
                            draft_slot["items"] = list(captured)
                        draft_event.set()
                # Rolling time-chunk auto-commit so long monologues stay fast (~3-4s/chunk)
                if args.chunk_sec > 0:
                    dur = now - rec_start_t
                    soft_pause = (dur >= max(3.0, args.chunk_sec * 0.7)) and (now - last_motion_t >= 0.45)
                    if soft_pause or dur >= args.chunk_sec:
                        with ui_lock:
                            has_words = bool(state["draft"].strip())
                            state["draft"] = ""
                        if has_words and active_frames >= 6:
                            commit_queue.put(captured)
                        # Keep ~0.25s overlap tail so a word on the chunk boundary isn't cut
                        overlap_cutoff = now - 0.25
                        captured = [it for it in captured if it[0] >= overlap_cutoff]
                        active_frames = 0
                        rec_start_t = captured[0][0] if captured else now
                        last_draft_t = now

        # Render live streaming HUD
        disp = cv2.flip(frame, 1)
        h, w = disp.shape[:2]
        with ui_lock:
            draft = state["draft"]
            draft_ms = state["draft_ms"]
            finalizing = state["finalizing"]
            hist = list(state["history"])

        # Top status bar
        top_ov = disp.copy()
        cv2.rectangle(top_ov, (0, 0), (w, 46), (18, 18, 18), -1)
        cv2.addWeighted(top_ov, 0.75, disp, 0.25, 0, disp)
        if recording:
            dot_col = (50, 60, 255)
            status = f"STREAMING ({now - rec_start_t:.1f}s | GPU {draft_ms:.0f}ms) - SPACE to stop"
        elif finalizing or not commit_queue.empty():
            dot_col = (0, 200, 255)
            q_left = commit_queue.qsize() + (1 if finalizing else 0)
            status = f"POLISHING ({q_left} chunk{'s' if q_left != 1 else ''} left)..."
        else:
            dot_col = (80, 230, 120)
            status = (
                f"LISTENING (motion {smooth_motion:.1f}/{args.motion_thresh:.1f})"
                if args.auto
                else "READY - Press SPACE and mouth silently (words appear live!)"
            )
        cv2.circle(disp, (20, 23), 8, dot_col, -1)
        cv2.putText(disp, status, (38, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)

        # Bottom HUD (stack order: LIVE draft on top, newest committed below, older underneath)
        lines_to_draw: list[tuple[str, tuple[int, int, int]]] = []
        if draft:
            for wrapped in _wrap_hud_lines(f"LIVE: {draft}", max_chars=48):
                lines_to_draw.append((wrapped, (255, 235, 90)))
        for idx_h, entry in enumerate(reversed(hist)):
            col = (255, 255, 255) if idx_h == 0 else (175, 175, 175)
            for wrapped in _wrap_hud_lines(entry, max_chars=48):
                lines_to_draw.append((wrapped, col))

        # Keep the top 6 wrapped lines (newest at top)
        lines_to_draw = lines_to_draw[:6]

        if lines_to_draw:
            line_h = 26
            box_h = 18 + line_h * len(lines_to_draw)
            bot_ov = disp.copy()
            cv2.rectangle(bot_ov, (0, h - box_h), (w, h), (15, 15, 15), -1)
            cv2.addWeighted(bot_ov, 0.80, disp, 0.20, 0, disp)
            for idx, (txt, col) in enumerate(lines_to_draw):
                y = h - box_h + 24 + idx * line_h
                cv2.putText(disp, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2)

        cv2.imshow("Real-Time Streaming Silent Typing (M1 GPU)", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if not recording:
                recording = True
                rec_start_t = now
                last_motion_t = now
                last_draft_t = now
                captured = []
                active_frames = 0
                with ui_lock:
                    state["draft"] = ""
            else:
                recording = False
                with ui_lock:
                    has_words = bool(state["draft"].strip())
                    state["draft"] = ""
                if captured and active_frames >= 5 and (has_words or (now - rec_start_t) < 1.2):
                    commit_queue.put(captured)
                captured = []
                active_frames = 0
        elif key == ord("c"):
            with ui_lock:
                state["history"].clear()
                state["draft"] = ""
        elif key == ord("q"):
            break

    stop_flag.set()
    cap.release()
    cv2.destroyAllWindows()
    commit_queue.put(None)
    t_commit.join(timeout=5.0)


if __name__ == "__main__":
    main()

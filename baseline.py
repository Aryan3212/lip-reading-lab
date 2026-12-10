"""Pure raw baseline lip-reading test (Auto-AVSR LRS3_V_WER19.1, no LLM, no personalization)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipelines.pipeline import InferencePipeline


def resolve_device(requested: str) -> str:
    req = requested.lower().strip()
    if req == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return req


def _open_working_camera(camera_idx: int | None, fps: int) -> tuple[cv2.VideoCapture, np.ndarray, int]:
    """Open the requested camera or auto-pick the first non-black macOS camera."""
    # Prefer index 1 first on macOS so we hit the built-in FaceTime HD Camera
    # without waking up iPhone Continuity Camera (typically index 0).
    candidates = [camera_idx] if camera_idx is not None else [1, 0, 2]
    for idx in candidates:
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, fps)

        # Warm up and check for non-black frames (Continuity Camera often returns all-zeros)
        best_frame = None
        for _ in range(25):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0 and float(frame.mean()) > 2.0:
                best_frame = frame
                break
            time.sleep(0.05)

        if best_frame is not None:
            print(f"Using camera index {idx} ({best_frame.shape[1]}x{best_frame.shape[0]})")
            return cap, best_frame, idx
        cap.release()

    raise RuntimeError(
        "No live (non-black) camera found on indices 0..2. "
        "Try passing --camera 1 or check System Settings -> Privacy & Security -> Camera."
    )


def record_webcam(
    output_path: Path, seconds: float = 0.0, fps: int = 25, camera_idx: int | None = None
) -> Path:
    """Record a 25 fps frontal webcam clip on macOS using OpenCV."""
    cap, first_frame, _ = _open_working_camera(camera_idx, fps=fps)

    height, width = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if seconds > 0:
        print(f"Webcam ready ({width}x{height})! Recording starts in 2 seconds for {seconds:.1f}s...")
        t_wait = time.perf_counter()
        while time.perf_counter() - t_wait < 2.0:
            ok, frame = cap.read()
            if ok and frame is not None:
                disp = cv2.flip(frame, 1)
                rem = max(0.0, 2.0 - (time.perf_counter() - t_wait))
                cv2.putText(
                    disp,
                    f"Get ready... {rem:.1f}s",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 215, 255),
                    2,
                )
                cv2.imshow("Lip-Reading Baseline (press Q to abort)", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release()
                writer.release()
                cv2.destroyAllWindows()
                sys.exit(0)

        print("RECORDING NOW — speak or mouth clearly toward the camera...")
        t_start = time.perf_counter()
        frame_interval = 1.0 / fps
        next_frame_t = t_start
        frames = 0
        while time.perf_counter() - t_start < seconds:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            now = time.perf_counter()
            if now >= next_frame_t:
                writer.write(frame)
                frames += 1
                next_frame_t += frame_interval

            disp = cv2.flip(frame, 1)
            elapsed = now - t_start
            cv2.circle(disp, (30, 35), 10, (0, 0, 255), -1)
            cv2.putText(
                disp,
                f"REC {elapsed:.1f}s / {seconds:.1f}s",
                (50, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )
            cv2.imshow("Lip-Reading Baseline (press Q to abort)", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    else:
        print(f"Webcam ready ({width}x{height})! Press SPACE to start/stop recording, Q to quit.")
        recording = False
        frames = 0
        frame_interval = 1.0 / fps
        next_frame_t = 0.0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            now = time.perf_counter()
            if recording and now >= next_frame_t:
                writer.write(frame)
                frames += 1
                next_frame_t = now + frame_interval

            disp = cv2.flip(frame, 1)
            if recording:
                cv2.circle(disp, (30, 35), 10, (0, 0, 255), -1)
                cv2.putText(
                    disp,
                    f"RECORDING ({frames / fps:.1f}s) - SPACE to stop",
                    (50, 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2,
                )
            else:
                cv2.putText(
                    disp,
                    "Press SPACE to record (Q to quit)",
                    (20, 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            cv2.imshow("Lip-Reading Baseline", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                if not recording:
                    recording = True
                    next_frame_t = time.perf_counter()
                    print("RECORDING...")
                else:
                    print("Stopped recording.")
                    break
            elif key == ord("q"):
                cap.release()
                writer.release()
                cv2.destroyAllWindows()
                sys.exit(0)

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    if frames == 0:
        raise RuntimeError("No frames were recorded. Press SPACE to start recording before stopping.")
    print(f"Saved {frames} frames ({frames / fps:.1f}s) -> {output_path}")
    return output_path


def run_lip_reading(video_path: Path, device: str, config_path: Path) -> str:
    print(f"Loading Auto-AVSR ({config_path.name}) on device='{device}'...")
    t0 = time.perf_counter()
    pipeline = InferencePipeline(
        str(config_path),
        detector="mediapipe",
        face_track=True,
        device=device,
    )
    t_load = time.perf_counter() - t0
    print(f"Model loaded in {t_load:.1f}s. Running visual lip-reading on {video_path.name}...")

    t1 = time.perf_counter()
    transcript = pipeline(str(video_path))
    t_infer = time.perf_counter() - t1

    print("\n================ RAW BASELINE LIP-READ ================")
    print(transcript)
    print("=======================================================")
    print(f"Inference time: {t_infer:.2f}s (device={device})")
    return transcript


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure baseline Auto-AVSR lip-reading test")
    parser.add_argument("--video", type=Path, help="Path to an existing video file")
    parser.add_argument("--webcam", action="store_true", help="Record a clip from the Mac webcam")
    parser.add_argument(
        "--seconds",
        type=float,
        default=0.0,
        help="Fixed recording duration in seconds (0 = press SPACE to start/stop)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("webcam_clip.mp4"),
        help="Where to save recorded webcam clip",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device: cpu (recommended baseline), auto, or mps",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/LRS3_V_WER19.1.ini"),
        help="Auto-AVSR config file",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Camera index (default: auto-detect first non-black camera)",
    )
    args = parser.parse_args()

    if not args.video and not args.webcam:
        parser.error("Provide either --webcam or --video /path/to/clip.mp4")

    video_path = args.video
    if args.webcam:
        video_path = record_webcam(args.out, seconds=args.seconds, camera_idx=args.camera)

    device = resolve_device(args.device)
    try:
        run_lip_reading(video_path, device=device, config_path=args.config)
    except Exception as exc:
        if device == "mps":
            print(f"\n[MPS fallback] MPS hit an unsupported op ({exc}); retrying on CPU...")
            run_lip_reading(video_path, device="cpu", config_path=args.config)
        else:
            raise


if __name__ == "__main__":
    main()

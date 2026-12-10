"""Auto-build a silent 25fps lip-reading dataset from talking videos using DeepFilterNet3 + Cohere Nano."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import torch

from pipelines.pipeline import InferencePipeline

VDENOISE_PROJECT = Path("/Users/aryanrahman/Projects/personal/Experiments/voice-denoise-cli")


def transcribe_video_via_vdenoise(video_path: Path, work_dir: Path) -> list[dict]:
    """Run DeepFilterNet3 + Cohere Transcribe 2 Nano via voice-denoise-cli and return word timestamps."""
    work_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem)
    json_path = work_dir / f"{safe_stem}_words.json"

    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        print(f"  [cached transcript] {video_path.name}: {len(data['words'])} words")
        return data["words"]

    wav_path = work_dir / f"{safe_stem}_df3.wav"
    print(f"  [1/2] DeepFilterNet3 denoising {video_path.name} ...")
    subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(VDENOISE_PROJECT),
            "vdenoise",
            "denoise",
            str(video_path),
            "--model",
            "deepfilternet3",
            "--audio-only",
            "-o",
            str(wav_path),
        ],
        check=True,
    )

    base_out = work_dir / f"{safe_stem}_words"
    print(f"  [2/2] Cohere Transcribe 2 Nano (M1 GPU) on {wav_path.name} ...")
    subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(VDENOISE_PROJECT),
            "vdenoise",
            "transcribe",
            str(wav_path),
            "--language",
            "en",
            "--mode",
            "clean",
            "--format",
            "json",
            "-o",
            str(base_out),
        ],
        check=True,
    )
    if wav_path.exists():
        wav_path.unlink()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    return data["words"]


def group_words_into_utterances(
    words: list[dict],
    min_dur: float = 2.0,
    max_dur: float = 5.2,
    pause_gap: float = 0.55,
    pad_sec: float = 0.15,
) -> list[dict]:
    """Group word timestamps into 2.0–5.2s utterances ideal for Auto-AVSR training."""
    utterances: list[dict] = []
    buf: list[dict] = []

    def flush() -> None:
        if not buf:
            return
        start = max(0.0, float(buf[0]["start"]) - pad_sec)
        end = float(buf[-1]["end"]) + pad_sec
        text = " ".join(str(w["word"]).strip() for w in buf).strip()
        # Keep only clean utterances with at least 3 words and reasonable duration
        n_words = len(text.split())
        if (end - start) >= min_dur and n_words >= 3:
            utterances.append({"start": start, "end": end, "text": text})
        buf.clear()

    for w in words:
        tok = str(w.get("word", "")).strip()
        if not tok:
            continue
        if buf:
            gap = float(w["start"]) - float(buf[-1]["end"])
            cur_dur = float(w["end"]) - float(buf[0]["start"])
            ends_sentence = str(buf[-1]["word"]).strip().endswith((".", "?", "!"))
            if (
                gap >= pause_gap
                or cur_dur >= max_dur
                or (ends_sentence and (float(buf[-1]["end"]) - float(buf[0]["start"])) >= min_dur)
            ):
                flush()
        buf.append(w)
    flush()
    return utterances


def slice_silent_clip(video_path: Path, start: float, end: float, out_path: Path) -> None:
    """Slice a muted, 25fps, 640px-wide clip cleanly via ffmpeg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.2, end - start)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur:.3f}",
        "-an",
        "-vf",
        "scale=640:-2,fps=25",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-slice talking videos into silent LoRA clips")
    parser.add_argument("videos", nargs="+", type=Path, help="Input English talking videos")
    parser.add_argument("--out-dir", type=Path, default=Path("auto_clips"))
    parser.add_argument(
        "--merge-manifest",
        type=Path,
        default=Path("train_clips/manifest.json"),
        help="Optional existing silent manifest to merge with",
    )
    parser.add_argument(
        "--combined-dir",
        type=Path,
        default=Path("train_clips_combined"),
        help="Output directory for combined manifest + tensor cache",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    work_dir = args.out_dir / "transcripts"
    clips_dir = args.out_dir / "clips"
    cache_dir = args.combined_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("Loading MediaPipe + Auto-AVSR dataloader for face/mouth validation...")
    pipeline = InferencePipeline(
        "configs/LRS3_V_WER19.1.ini", detector="mediapipe", face_track=True, device="cpu"
    )

    auto_entries: list[dict] = []
    clip_idx = 0

    for video_path in args.videos:
        print(f"\n=== Processing {video_path.name} ===")
        words = transcribe_video_via_vdenoise(video_path, work_dir)
        utterances = group_words_into_utterances(words)
        print(f"  Grouped {len(words)} words -> {len(utterances)} candidate utterances")

        kept = 0
        dropped = 0
        for utt in utterances:
            clip_idx += 1
            clip_path = clips_dir / f"auto_{clip_idx:04d}.mp4"
            if not clip_path.exists():
                slice_silent_clip(video_path, utt["start"], utt["end"], clip_path)

            cache_file = cache_dir / f"{clip_path.stem}.pt"
            if cache_file.exists():
                kept += 1
                auto_entries.append({"clip": str(clip_path), "text": utt["text"], "source": video_path.name})
                continue

            try:
                landmarks = pipeline.process_landmarks(str(clip_path), None)
                valid_ratio = sum(1 for lm in landmarks if lm is not None) / max(len(landmarks), 1)
                if valid_ratio < 0.85:
                    dropped += 1
                    continue
                video_tensor = pipeline.dataloader.load_data(str(clip_path), landmarks)
                if video_tensor.shape[1] < 20:  # < 0.8s
                    dropped += 1
                    continue
                torch.save(video_tensor.cpu(), cache_file)
                kept += 1
                auto_entries.append({"clip": str(clip_path), "text": utt["text"], "source": video_path.name})
            except Exception as exc:
                dropped += 1
                print(f"    [skip {clip_path.name}] {exc}")

        print(f"  Kept {kept} clean face/mouth clips, dropped {dropped}")

    # Merge with existing silent-mouthed calibration clips (and copy/symlink their cached tensors)
    combined: list[dict] = list(auto_entries)
    if args.merge_manifest and args.merge_manifest.exists():
        existing = json.loads(args.merge_manifest.read_text(encoding="utf-8"))
        old_cache_dir = args.merge_manifest.parent / "cache"
        for entry in existing:
            clip_p = Path(entry["clip"])
            old_pt = old_cache_dir / f"{clip_p.stem}.pt"
            new_pt = cache_dir / f"{clip_p.stem}.pt"
            if old_pt.exists() and not new_pt.exists():
                new_pt.symlink_to(old_pt.resolve())
            combined.append({"clip": str(clip_p), "text": entry["text"], "source": "silent_webcam"})
        print(f"\nMerged {len(existing)} silent-mouthed clips + {len(auto_entries)} auto-labeled clips = {len(combined)} total!")

    args.combined_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = args.combined_dir / "manifest.json"
    manifest_out.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"Saved combined manifest -> {manifest_out} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

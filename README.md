# lip-reading-lab

Local, personalized **100% silent webcam lip-reading & real-time streaming** on **Apple Silicon (M1 MacBook Air, 8 GB RAM)** — zero microphone audio required.

Built on **Auto-AVSR** (`LRS3_V_WER19.1`, 250M Conformer) with lightweight pure-PyTorch **LoRA personalization** (`rank=8`, 3.4 MB adapter, **0.35%** trainable parameters) trained on M1 GPU (`mps`) and live ~200 ms M1 GPU CTC streaming.

## What This Repo Adds

Building on top of **Auto-AVSR** and **Chaplin**, this experiment explores **per-speaker LoRA personalization** on an 8 GB Apple Silicon Mac (`lora.py`, `train_lora.py`, `sweep_lora.py`):

- **M1 GPU (`mps`) LoRA training:** Pure-PyTorch `rank=8` LoRA adapters (~885K trainable parameters, 0.35% of the 250M backbone, 3.4 MB checkpoint).
- **BatchNorm freezing for batch-size-1 stability:** Keeping all `BatchNorm1d/2d/3d` layers (including Conformer `ConvModule` layers) in `.eval()` mode during gradient accumulation prevented validation loss drift.
- **Visual augmentation & early stopping:** Horizontal flip, mild brightness/contrast jitter, and short time masking with validation-loss checkpointing.
- **CTC/LM decode alignment:** Matching decode `ctc_weight=0.3` to training (`0.3 * loss_ctc + 0.7 * loss_att`) with `lm_weight=0.2`.

On held-out 100% silent-mouthing recordings, these additions reduced Word Error Rate from **`62.4%` → `21.5%`** on 9 complete unseen sentences (and **`96.7%` → `13.3%`** on the 3-sentence core set).

## Key Results (Held-Out 100% Silent Mouthing Eval)

| Evaluation Set | Base Auto-AVSR (`ctc=0.3, lm=0.2`) | Personalized LoRA (`lora_sweep_r8.pt`) |
| :--- | :---: | :---: |
| **3-Sentence Core Eval** (30 words, `ctc=0.1` base) | `96.7%` WER | **`13.3%` WER** (`4/30` errors; 2/3 sentences `0.0%` WER) |
| **10-Sentence Full Eval** (104 words) | `65.4%` WER | **`28.8%` WER** (`30/104` errors; 4/10 sentences `0.0%` WER) |
| **9 Complete Eval Clips** (93 words, excl. clipped 1.9s #09) | `62.4%` WER | **`21.5%` WER** (~3× fewer errors) |

Full experimental progression, `BatchNorm1d` batch-size-1 fix, rank/decode sweeps, and next steps are documented in [LIP_READING_SUMMARY.md](LIP_READING_SUMMARY.md), [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md), and [DEEP_RESEARCH_REPORT.md](DEEP_RESEARCH_REPORT.md).

## Quickstart (Apple Silicon Mac)

```bash
# 1. Create Python 3.11 environment and install dependencies
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  "hydra-core>=1.3.2" "opencv-python>=4.5.5.62" "scipy>=1.3.0" \
  "scikit-image>=0.13.0" "av>=10.0.0" "six>=1.16.0" \
  "mediapipe<0.10.20" torch torchvision torchaudio huggingface-hub sentencepiece

# 2. Download pretrained Auto-AVSR LRS3_V_WER19.1 + lm_en_subword weights
bash setup.sh

# 3. Run real-time M1 GPU streaming silent lip-reading (CTC-only fast mode, ~200ms)
.venv/bin/python silent_stream.py --camera 1 --ctc-only --copy

# Or with beam polishing + live typing into your active macOS app
.venv/bin/python silent_stream.py --camera 1 --auto --type
```

### Personalize to Your Own Lips (LoRA on M1 GPU)

```bash
# Record 25 silent calibration clips via webcam teleprompter and train LoRA on M1 GPU
.venv/bin/python train_lora.py --record --count 25 --rank 8 --dropout 0.10 \
  --weight-decay 0.02 --lr 2e-4 --epochs 16 --augment --device mps

# Evaluate base vs. your personalized LoRA on held-out eval_script.txt
.venv/bin/python eval_baseline.py --count 10 --lora lora_adapter.pt --compare-base
```

## Project Structure

- `silent_stream.py` — Real-time M1 GPU streaming silent lip-reader (live `LIVE:` draft, motion gating, rolling time-chunks, stack HUD, optional `--type` & `--copy`)
- `silent_type.py` — Phrase-level push-to-mouth / auto-VAD silent typing prototype
- `lora.py` & `train_lora.py` — Pure-PyTorch LoRA injection + M1 GPU trainer (frozen `BatchNorm1d/2d/3d`, visual augmentation, early stopping)
- `sweep_lora.py` — Automated LoRA rank (`4, 8, 16`) and CTC/LM decode sweep
- `eval_baseline.py` — 25 fps timestamp-aligned webcam teleprompter & WER evaluator
- `auto_dataset.py` — Automated muted 25 fps dataset builder from talking videos
- `eval_script.txt` & `train_script.txt` — Phonetically & visemically balanced scripts
- `lora_sweep_r8.pt` — Winning personalized `rank=8` LoRA adapter (3.4 MB)

## Attribution & Licenses

This repository builds directly on the following open-source projects and research. All original licenses and copyright headers are preserved:

- **[Chaplin](https://github.com/amanvirparhar/chaplin)** by Amanvir Parhar — initial repository layout, ESPnet/MediaPipe inference wrapper, and Hugging Face weight mirrors (`Amanvir/LRS3_V_WER19.1`, `Amanvir/lm_en_subword`). See [LICENSE](LICENSE).
- **[Auto-AVSR](https://github.com/mpc001/auto_avsr)** by Pingchuan Ma et al. (Imperial College London) — Visual Speech Recognition Conformer/Transformer architecture and `pipelines/` inference code (**Apache-2.0**). Note: pretrained `LRS3_V_WER19.1` weights are subject to the upstream LRS3 dataset non-commercial research terms.
- **[ESPnet](https://github.com/espnet/espnet)** — Conformer encoder, Transformer decoder, and joint CTC/attention beam search (**Apache-2.0**).
- **[MediaPipe](https://github.com/google-ai-edge/mediapipe)** — Face detection and mouth ROI alignment (**Apache-2.0**).

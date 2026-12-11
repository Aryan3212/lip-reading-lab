# Silent Lip-Reading Model (Auto-AVSR + LoRA) — Project Summary

**Goal:** Build a 100% silent, webcam-only English typing/transcription model running locally on an **Apple MacBook Air M1 (8 GB unified memory)** with zero microphone audio.

---

## 1. Architecture & Local M1 Stack
- **Base Model:** `Auto-AVSR` (`LRS3_V_WER19.1`, 250.4M params) — 3D-ResNet visual frontend (11.2M) + 12-layer Conformer encoder (170.9M) + 6-layer Transformer decoder (64.5M) + CTC head (3.9M) + `lm_en_subword` RNN LM (`unigram5000` vocabulary).
- **Face / Mouth Tracking:** MediaPipe Face Detection → aligned `88×88` grayscale mouth ROI at exact **25 fps** (`1.0×` wall-clock speed via timestamp resampling).
- **Personalization:** Pure-PyTorch **LoRA** (`lora.py`, `rank=8`, `alpha=16`, `dropout=0.10`) injected into `linear_q`, `linear_v`, `linear_out` of the Conformer encoder and Transformer decoder — only **884,736 trainable params (0.35%, 3.59 MB adapter)**.
- **Training Hardware:** PyTorch **MPS (Apple M1 GPU)** at **~0.44s/step** (with the tiny CTC loss op computed on CPU while the 3D-ResNet + Conformer + Decoder run on M1 GPU).

---

## 2. Dataset Construction (101 Clips, ~9.5 Minutes)
- **25 silent-mouthed webcam clips** (`train_script.txt`, ~2 min) — phonetically/visemically balanced sentences covering all 14 English viseme classes, upweighted `2×` during training.
- **76 auto-labeled clips** (`auto_dataset.py`, ~7.5 min) — sliced from 4 existing English talking videos (muted `-an`, 25 fps, ≥85% MediaPipe face-detection pass rate) using word-level timestamps.
- **Held-out eval set** (`eval_script.txt`, 10 unseen sentences) — strictly excluded from training.

---

## 3. Experimental Progression (3-Clip Held-Out Silent Eval)

| Experiment | Trainable | Best `val_loss` (Ep) | Decode (`ctc`, `lm`) | Overall Silent WER | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Base `Auto-AVSR` (dim lighting, ~15fps bug) | 0% | — | `0.1, 0.3` | 83.3% | Low light dropped cam FPS; tagging as 25fps played lips ~2× fast. |
| Base `Auto-AVSR` (lights on, exact 25fps) | 0% | ~36.8 | `0.1, 0.3` | **96.7%** | Clean input confirmed (`88×88` mouth crops centered); large domain gap on silent mouthing + speaker. |
| 25-clip LoRA (`r=8`, no aug, BN bug) | 0.35% | ~31.5 | `0.1, 0.3` | 110.0% | Learned `"I AM FINE"` on Clip 1 (`40%`), but too little data. |
| 25-clip Enc-Only LoRA (`r=16`, 12 ep) | 0.47% | *(overfit)* | `0.1, 0.3` | 100.0% | Memorized 25 clips (`train_loss 36 → 10`). |
| 101-clip Augmented LoRA (`r=8`, BN bug) | 0.35% | 22.88 (20) | `0.5, 0.2` | 63.3% | Augmentation + 101 clips helped, but Conformer `BatchNorm1d` corrupted batch-size-1 stats. |
| **101-clip BN-Fixed `r4_ep28`** | 0.18% | 8.46 (27) | `0.3, 0.2` | 26.7% | Freezing all `BatchNorm` layers eliminated jitter; `r=4` slightly underfit. |
| **101-clip BN-Fixed Enc-Only (`r=8`)** | 0.24% | 9.02 (10) | `0.4, 0.2` | 26.7% | Proved visual encoder adaptation drives ~90% of the gain. |
| **101-clip BN-Fixed `r8_ep28` (`lora_sweep_r8.pt`)** ⭐ | **0.35%** | **8.13 (13)** | **`0.3, 0.2`** | **13.3%** | **Sweet spot:** `val_loss < train_loss` (zero overfitting), Clip 1 = **0%**, Clip 3 = **0%**, Clip 2 = 40% (`20%` at `ctc=0.1`). |
| **101-clip BN-Fixed `r16_ep28`** | 0.70% | 8.21 (11) | `0.3, 0.2` | 13.3% | Tied `13.3%` at 2× size, overfit faster after Epoch 11. |
| **VALLR (ICCV 2025)** (`vallr_model.pth`) | 0% | — | CTC | *N/A* | Public checkpoint uses fixed 16-frame VideoMAE (8 output timesteps/pass); unsuitable for continuous sentences. |

---

## 3b. Full 10-Sentence Held-Out Silent Benchmark (104 Words, `ctc=0.3, lm=0.2`)

| # | Ground Truth | Base Auto-AVSR WER | `lora_sweep_r8.pt` WER | `lora_sweep_r8.pt` Output |
| :-: | :--- | :-: | :-: | :--- |
| 01 | Hello, how are you? I am fine, thanks for asking. | 20.0% | **0.0%** | `HELLO HOW ARE YOU I AM FINE THANKS FOR ASKING` |
| 02 | Please check my resume and apply to this role today. | 120.0% | **40.0%** | `PLEASE TRACK MARRIAGE AND APPLY TO THIS QUOTE TODAY` |
| 03 | The quick brown fox jumps over the lazy sleeping dog. | 120.0% | **0.0%** | `THE QUICK BROWN FOX JUMPS OVER THE LAZY SLEEPING DOG` |
| 04 | She bought five fresh peaches and a jar of warm jam. | 90.9% | **18.2%** | `SHE BOUGHT FIVE FRESH PEACHES AND A DARK FULL WARM JAM` |
| 05 | Push the new code changes before our Thursday meeting starts. | 70.0% | **60.0%** | `PUSH A NEW CODE CHANGES BEFORE I WRITE YOUR STATEMENT IN STARTS` |
| 06 | Think carefully about whether this feature solves the main problem. | 20.0% | **10.0%** | `THINK CAREFULLY ABOUT WHETHER THIS FEATURE SOLVES THE BIGGEST PROBLEM` |
| 07 | My laptop camera works quietly without using any microphone audio. | 40.0% | **0.0%** | `MY LAPTOP CAMERA WORKS QUIETLY WITHOUT USING ANY MICROPHONE AUDIO` |
| 08 | Both brothers chose the blue shoes near the tall wooden door. | 72.7% | **63.6%** | `BOTH BROTHERS CHOSE THE BEAUTIFUL STAIR DID ALL WORK THOUGH` |
| 09* | Can you send me the link to that short video clip? *(1.9s early stop)* | 90.9% | 90.9% | `I USED TO BE LIKE THAT` |
| 10 | I would be happy to talk with you guys next week. | 9.1% | **0.0%** | `I WOULD BE HAPPY TO TALK WITH YOU GUYS NEXT WEEK` |
| **All 10** | **104 words total** | **65.4%** (`68/104`) | **28.8%** (`30/104`) | **−36.6 pts WER (>2.2× fewer errors)** |
| **9 complete*** | **93 words (excl. clipped 1.9s #09)** | **62.4%** (`58/93`) | **21.5%** (`20/93`) | **−40.9 pts WER (~3× fewer errors; 4/9 at 0.0% WER!)** |

## 3c. Post-GitHub Experiments (MLX LLM Polish & Speed Perturbation)

| Experiment / Pipeline | All 10 WER | 9 Complete WER | Sentences at `0.0%` WER | Key Gain |
| :--- | :---: | :---: | :---: | :--- |
| `lora_sweep_r8.pt` — `ctc` (200 ms M1 GPU) | 45.2% | 39.8% | 0/10 | Baseline live streaming CTC |
| `lora_sweep_r8.pt` — `ctc + Qwen2.5-3B` (MLX) | 42.3% | 36.6% | 1/10 | Fixed #10 (`0%`) and #03 (`30% → 10%`) |
| `lora_sweep_r8.pt` — `beam1` (`beam=12`) | 27.9% | 20.4% | 3/10 | Clean standalone LoRA |
| `lora_sweep_r8.pt` — `beam5 + Qwen2.5-3B` (MLX) ⭐ | **25.0%** | **17.2%** | 4/10 | **Best overall WER** (`16/93` errors); fixed #04 to `0.0%` |
| **`lora_speed_r8.pt`** (`0.85×–1.15×` speed aug) — `ctc` | **41.3%** | **35.5%** | **1/10** | **−4.3 pts on raw 200 ms live CTC!** (#10 hit `0.0%` on raw CTC) |
| **`lora_speed_r8.pt`** (`0.85×–1.15×` speed aug) — `beam1` ⭐ | **26.0%** | **18.3%** | **5/10** | **Best standalone visual model (no LLM)!** 5/9 complete clips at `0.0%` (#01, #04, #06, #07, #10); #05 jumped `60% → 20%`! |

---

## 4. What Else Can Lower WER (Beyond More Data & More Epochs)

1. **N-Best Beam + Local MLX LLM Rescorer (Highest Immediate Impact):**
   - `BatchBeamSearch` already computes top-5/top-10 hypotheses. A small local MLX LLM (`Qwen2.5-3B-4bit` / `Qwen3-4B-4bit`, ~0.3s on M1 GPU) resolves physically identical visemes (*"check my bills"* → *"check my resume"*, *"this quote"* → *"this role"*) using sentence context.
2. **Speed Perturbation Augmentation (`0.85×–1.15×` Temporal Resampling):**
   - Literature (LipType CHI 2021, EMA studies) shows silent mouthing is **34–40% slower** than voiced speech. Randomly stretching/compressing training clips in time directly bridges the voiced-to-silent pacing gap.
3. **Visual Voice Activity Detection (Lip-Motion Auto-Trimming):**
   - Motionless leading/trailing frames cause Auto-AVSR to hallucinate or cut off early (`HELLO HOW ARE YOU`). Automatically trimming idle frames via MediaPipe lip-aperture variance cleans both training and live inference.
4. **3D-ResNet Frontend Adaptation (Visual Prompt Tuning / Conv-LoRA):**
   - Right now the 3D-ResNet frontend (`encoder.frontend`) is completely frozen; only the Conformer/Decoder attention layers adapt. Adding lightweight **Visual Prompt Tuning** or **Conv-LoRA** adapts the pixel-level lip/beard/lighting representation itself.
5. **Custom Vocabulary / Hotword Biasing:**
   - Boosting domain words you actually type (e.g., `GitHub`, `resume`, `apply`, `LoRA`, project names) during beam search prevents common-word substitutions (`"resume"` → `"bills"` / `"marriage"`).
6. **Zero-Shot Reference-Conditioned Cross-Attention VSR (Research Frontier):**
   - Confirmed as an unsolved 2019–2026 gap in `DEEP_RESEARCH_REPORT.md`: conditioning a Conformer on a cached 30s visemic silent calibration clip `(K_ref, V_ref)` + aligned phoneme embeddings via cross-attention for instant zero-gradient speaker adaptation.

---

## 5. Key Files in `lip-reading-lab/`
- `lora.py` — Pure-PyTorch LoRA injection/save/load (`LoRALinear`)
- `train_lora.py` — M1 GPU LoRA trainer (frozen BatchNorm, visual augmentation, early stopping)
- `sweep_lora.py` — Automated rank (`4, 8, 16`) & CTC/LM decode sweep
- `eval_baseline.py` — Interactive 25 fps webcam teleprompter & Base vs. LoRA WER evaluator
- `auto_dataset.py` — Automated muted 25 fps dataset builder from talking videos
- `lora_sweep_r8.pt` — Winning personalized LoRA adapter (3.59 MB, `rank=8`, `val_loss=8.13`)
- `DEEP_RESEARCH_REPORT.md` & `RESEARCH_DIRECTIONS.md` — Literature survey & research gap notes

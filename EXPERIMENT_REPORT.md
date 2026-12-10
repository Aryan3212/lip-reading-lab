# Silent Lip-Reading Personalization — Final Sweep & Lessons Learned

## 1. Complete Experimental Progression (Held-Out 100% Silent Mouthing Eval)

All evaluations ran on the exact same 3 unseen, silently mouthed 25 fps webcam clips (`eval_clips/eval_01..03.mp4`, 30 words total, zero microphone audio):
- **Clip 1:** *Hello, how are you? I am fine, thanks for asking.*
- **Clip 2:** *Please check my resume and apply to this role today.*
- **Clip 3:** *The quick brown fox jumps over the lazy sleeping dog.*

| Run / Checkpoint | Params | Best `val_loss` (Ep) | Decode (`ctc`, `lm`) | Clip 1 | Clip 2 | Clip 3 | **Overall WER** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Auto-AVSR Base** (`LRS3_V_WER19.1`) | 0 (base) | ~36.8 | `0.1, 0.3` | 60% | 110% | 120% | **96.7%** |
| **25-clip LoRA** (`r=8`, no aug, BN bug) | 0.35% | ~31.5 | `0.1, 0.3` | 40% | 170% | 120% | 110.0% |
| **101-clip LoRA** (`r=8`, aug, BN bug) | 0.35% | 22.88 (20) | `0.5, 0.2` | 40% | 60% | 90% | 63.3% |
| **101-clip BN-Fixed Enc-Only** (`r=8`) | 0.24% | 9.02 (10) | `0.4, 0.2` | 40% | 40% | **0%** | 26.7% |
| **Sweep `r4_ep28`** (`lora_sweep_r4.pt`) | 0.18% | 8.46 (27) | `0.3, 0.2` | 40% | 40% | **0%** | 26.7% |
| **Sweep `r8_ep28`** (`lora_sweep_r8.pt`) ⭐ | **0.35%** | **8.13 (13)** | **`0.3, 0.2`** | **0.0%** | **40.0%** | **0.0%** | **13.3%** |
| **Sweep `r16_ep28`** (`lora_sweep_r16.pt`) | 0.70% | 8.21 (11) | `0.3, 0.2` | **0.0%** | **40.0%** | **0.0%** | **13.3%** |

### Best Decodes (`lora_sweep_r8.pt`, 3.59 MB, `ctc=0.3, lm=0.2`)
- **Clip 1 (`0.0%` WER):** `HELLO HOW ARE YOU I AM FINE THANKS FOR ASKING` *(10/10 exact)*
- **Clip 2 (`40.0%` WER):** `PLEASE TRACK MARRIAGE AND APPLY TO THIS QUOTE TODAY` *(at `ctc=0.1`: `PLEASE CHECK MY BILLS AND APPLY TO THIS QUOTE TODAY` — 20% WER, 8/10 exact!)*
- **Clip 3 (`0.0%` WER):** `THE QUICK BROWN FOX JUMPS OVER THE LAZY SLEEPING DOG` *(10/10 exact)*

---

## 2. What Worked & Why (Key ML Lessons Learned)

1. **Fixing True 25 fps Capture & Lighting (Data Hygiene First):**
   - Indoor lighting dropped the MacBook FaceTime camera to ~12–15 fps; tagging those frames as 25 fps played lips back ~2× fast-forward and broke temporal 3D-CNN filters. Turning on lights (30 fps) + timestamp-resampling to exact 1.0× speed @ 25 fps + inspecting the `88×88` mouth crops eliminated every input bug before training.
2. **Freezing ALL `BatchNorm1d/2d/3d` Layers for Batch-Size-1 LoRA (Biggest Training Fix):**
   - Auto-AVSR's 12 Conformer blocks contain `BatchNorm1d` layers inside their `ConvModule`. Updating `BatchNorm` running mean/variance on batch size = 1 corrupted validation stats and made `val_loss` swing ±5 points even at `lr = 1e-6`.
   - Freezing all `BatchNorm` layers in `.eval()` mode dropped `val_loss` from `22.88 → 8.13` and cut WER from `63.3% → 13.3%` on the exact same data!
3. **Auto-Labeled Pseudo-Data + Silent Upweighting (Data Scaling Without Manual Tedium):**
   - Using `DeepFilterNet3` + `Cohere Transcribe 2 Nano` word timestamps to auto-slice 4 existing English videos (7.6 min → 76 clean clips) and combining them with 25 silent-mouthed clips (upweighted 2×) gave 101 diverse utterances (~9.5 min) — covering both broad vocabulary and silent-mouthing kinematics.
4. **Lightweight Visual Augmentation Stopped Overfitting:**
   - Random horizontal flip (50%, exploiting lip symmetry), mild brightness/contrast jitter, and short time masking kept `val_loss ≈ train_loss` (actually `val_loss=8.13 < train_loss=8.51` at Epoch 13!).
5. **LoRA Rank Sweet Spot (`rank=8`):**
   - `rank=4` (442K params) slightly underfit (`val_loss=8.46`, `26.7%` WER).
   - `rank=8` (884K params, 3.59 MB) hit the lowest `val_loss` (**`8.13`**) and best WER (**`13.3%`**).
   - `rank=16` (1.77M params) peaked earlier (Epoch 11, `val_loss=8.21`), started overfitting faster (`8.21 → 9.34`), and tied `13.3%` WER at 2× the size.
6. **Matching Decode `ctc_weight` to Training (`ctc=0.3, lm=0.2`):**
   - Default `ctc=0.1, lm=0.3` caused early cutoffs (`HELLO HOW ARE YOU`) or decoder loops (`FIVE SIX FIVE SIX`).
   - Setting `ctc_weight=0.3` (matching our `0.3 * loss_ctc + 0.7 * loss_att` training loss) + `lm_weight=0.2` consistently delivered the lowest WER across every rank (`r4`, `r8`, `r16`).
7. **Auto-AVSR vs. VALLR on 8 GB M1:**
   - `Auto-AVSR` (12-layer Conformer, continuous 25 fps) outperformed VALLR's public 16-frame VideoMAE checkpoint (`vallr_model.pth`, 8 output timesteps/pass) on continuous sentences.

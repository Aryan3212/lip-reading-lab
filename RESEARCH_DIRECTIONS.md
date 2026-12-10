# Research Directions — Personalized Silent Lip Reading (VSR)

## Potential Research Direction: Zero-Shot / Reference-Conditioned Speaker-Adaptive VSR via Cross-Attention

Most existing Visual Speech Recognition (VSR) personalization methods (e.g., *Personalized Lip Reading*, AAAI 2025) rely on gradient-based adaptation per user (LoRA, visual prompt tuning, or speaker-dependent adapters). In contrast, audio Target Speaker Extraction (e.g., USEF-TSE, VoxLock) and zero-shot voice cloning achieve instant personalization by conditioning a transformer on a short **reference enrollment clip** via cross-attention or speaker embeddings—no per-user fine-tuning required.

### Deep Research Prompt (Copy-Paste Ready)

> Conduct a comprehensive literature and open-source survey (2019–2026 across CVPR, ICCV, ECCV, NeurIPS, ICML, AAAI, ICASSP, Interspeech, and arXiv) on **zero-shot and few-shot speaker-adaptive Visual Speech Recognition (VSR / silent lip reading)**—specifically investigating whether any prior work or open-source model conditions a VSR model on a **reference enrollment video (or reference video + known calibration text)** via **cross-attention, in-context learning, or visual speaker embeddings** without per-speaker gradient fine-tuning.
>
> Please cover:
> 1. **Existing Speaker-Adaptive VSR methods:** Compare gradient-based adaptation (e.g., LoRA, Visual Prompt Tuning, *Personalized Lip Reading* AAAI 2025, speaker-adaptive layers/i-vectors/d-vectors) vs. zero-shot/in-context conditioning.
> 2. **Cross-attention & Reference-Conditioned VSR:** Has anyone built a transformer/conformer VSR model that takes `(reference_mouth_video, optional_reference_transcript)` alongside `target_mouth_video` via cross-attention (analogous to USEF-TSE in audio or in-context speech models)? List every paper, repo, and benchmark.
> 3. **Viseme / Phoneme Calibration Scripts:** Has any work studied using a short, phonetically/visemically complete calibration utterance (e.g. ~10–60s of deliberate mouthing) as a visual prompt or enrollment key for a VSR model?
> 4. **Open-Source Checkpoints & Edge Feasibility:** Which open-source models/weights actually exist today that can run locally on consumer Apple Silicon (8–16 GB unified memory), and what are their LRS2/LRS3 WER benchmarks?
> 5. **Research Gap Assessment:** Clearly identify what has *already* been solved vs. where a genuine, publishable or productizable research gap still exists.

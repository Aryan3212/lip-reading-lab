# Zero-Shot and Few-Shot Speaker-Adaptive Visual Speech Recognition: Literature Survey, Open-Source Landscape, and Research Gap Analysis (2019–2026)

*Archived from Deep Research report (2026-12-09).*

## Executive Summary
A comprehensive survey of Visual Speech Recognition (VSR) literature across CVPR, ICCV, ECCV, NeurIPS, ICML, AAAI, ICASSP, Interspeech, IEEE journals, and arXiv from 2019 through 2026 points to a clear central conclusion: **no peer-reviewed model or open-source repository identified in this survey conditions an open-vocabulary VSR Transformer or Conformer on a target speaker's reference mouth video (with or without a known calibration transcript) via feedforward cross-attention or visual in-context learning without per-speaker gradient fine-tuning.**

Whereas audio Target Speaker Extraction (USEF-TSE, VoxLock) and audio ASR (Speech-Based In-Context Learning for Whisper) have demonstrated strong gradient-free speaker adaptation, speaker-adaptive VSR remains almost entirely anchored in per-speaker gradient optimization (PEFT: user-dependent padding, multi-form visual prompt tuning, Conv-LoRA, and dual vision-language LoRA in *Personalized Lip Reading*, AAAI 2025).

## Key Gaps Identified
1. **Gap 1 — Zero-Shot Reference-Conditioned VSR via Transcript-Aligned Cross-Attention & Visual-Speech ICL:** No published architecture conditions a VSR Conformer or multimodal LLM on `(reference_mouth_video, optional_reference_transcript)` without per-speaker gradient updates.
2. **Gap 2 — Information-Dense Visemic Calibration Scripts:** No study has quantified WER-per-second efficiency of a phonetically/visemically complete 15–60s calibration utterance vs. uncurated speech (AAAI 2025 reports only a 1.1-pt WER drop at 1 min of uncurated video on VoxLRS-SA: 47.3% → 46.2%).
3. **Gap 3 — Joint Speaker + Silent-Mode Calibration (Voiced-to-Silent Shift):** Speech-production studies document pronounced labial hypoarticulation, 34–40% slower silent speaking speed, and up to an 8.5% accuracy drop when voiced-trained models (LRS2/LRS3/VoxCeleb2) are evaluated on silent mouthing.
4. **Gap 4 — Commercially Permissive, Edge-Native Personalized VSR:** Almost all competitive open-source VSR checkpoints inherit non-commercial research licenses from LRS2/LRS3 or Meta AV-HuBERT.

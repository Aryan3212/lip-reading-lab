"""Reference-Conditioned Cross-Attention for Zero-Shot Speaker-Adaptive VSR.

Inspired by USEF-TSE (audio target speaker extraction) and voice-conversion
conditioning: computes reference Keys & Values (K_ref, V_ref) once from a short
calibration mouth video (+ optional aligned text/viseme embeddings), then injects
speaker-specific articulatory cues into target Conformer frames via a zero-init
gated Cross Multi-Head Attention residual block.

Because the residual gate initializes at 0.0, inserting this block into pretrained
Auto-AVSR preserves 100% of the pretrained checkpoint's behavior at step 0.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ReferenceCrossAttentionBlock(nn.Module):
    """Zero-initialized gated cross-attention conditioning target frames on a reference clip."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 8,
        dropout: float = 0.1,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        # Optional transcript-aligned token embedding fused into reference values (V_ref)
        self.token_embed = nn.Embedding(vocab_size, d_model) if vocab_size else None
        # Zero-init gates so step-0 output == untouched pretrained encoder output
        self.attn_gate = nn.Parameter(torch.zeros(1))
        self.ffn_gate = nn.Parameter(torch.zeros(1))

    def encode_reference_kv(
        self,
        ref_feats: torch.Tensor,
        ref_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute (K_ref, V_ref) once per user calibration clip and cache on device.

        Args:
            ref_feats: [B, T_ref, D] visual encoder features of calibration mouth video.
            ref_token_ids: optional [B, L_ref] token IDs of the known calibration transcript.
        """
        k_ref = self.norm_kv(ref_feats)
        v_ref = k_ref

        if self.token_embed is not None and ref_token_ids is not None:
            # Interpolate calibration token embeddings smoothly across T_ref frames
            # (approximates forced alignment; swap in CTC forced alignment for sharper KV fusion)
            tok_emb = self.token_embed(ref_token_ids)  # [B, L_ref, D]
            tok_aligned = torch.nn.functional.interpolate(
                tok_emb.transpose(1, 2),
                size=ref_feats.size(1),
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
            v_ref = v_ref + tok_aligned

        return k_ref, v_ref

    def forward(
        self,
        target_feats: torch.Tensor,
        ref_kv: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Condition target visual features on cached (K_ref, V_ref)."""
        k_ref, v_ref = ref_kv
        q = self.norm_q(target_feats)
        attn_out, _ = self.cross_attn(query=q, key=k_ref, value=v_ref, need_weights=False)
        x = target_feats + torch.tanh(self.attn_gate) * attn_out
        x = x + torch.tanh(self.ffn_gate) * self.ffn(x)
        return x


class VisualPromptAdapter(nn.Module):
    """Lightweight Visual Prompt Tuning (VPT) prepended to Conformer sequence features."""

    def __init__(self, num_prompts: int = 8, d_model: int = 768) -> None:
        super().__init__()
        self.prompts = nn.Parameter(torch.randn(1, num_prompts, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        return torch.cat([self.prompts.expand(b, -1, -1), x], dim=1)

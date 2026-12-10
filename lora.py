"""Minimal pure-PyTorch LoRA adapter for Auto-AVSR Conformer/Transformer layers."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear with a frozen base weight and trainable low-rank A/B."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.dropout(x) @ self.lora_a.t()) @ self.lora_b.t()
        return out + delta * self.scaling


TARGET_SUFFIXES = ("linear_q", "linear_v", "linear_out")


def inject_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_suffixes: tuple[str, ...] = TARGET_SUFFIXES,
    name_prefix: str = "",
) -> tuple[int, int]:
    """Freeze all base parameters and inject LoRA into matching Linear modules."""
    for p in model.parameters():
        p.requires_grad_(False)

    replaced = 0
    for name, module in list(model.named_modules()):
        if (
            isinstance(module, nn.Linear)
            and name.startswith(name_prefix)
            and name.endswith(target_suffixes)
        ):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if replaced == 0:
        raise RuntimeError(f"No Linear layers matched suffixes {target_suffixes}")
    return trainable, total


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if "lora_a" in k or "lora_b" in k
    }


def save_lora(model: nn.Module, path: Path, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lora": lora_state_dict(model), "meta": meta or {}}
    torch.save(payload, path)


def load_lora(model: nn.Module, path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(payload["lora"], strict=False)
    del missing
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA keys: {unexpected[:5]}")
    return payload.get("meta", {})

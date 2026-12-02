"""Low-rank adapters for the pinned LRF-IMU 1D architectures.

The pretrained modules are loaded strictly before adapter injection. Original
weights are frozen; only LoRA A/B parameters are trainable. Grouped convolutions
are intentionally left frozen because the upstream long-kernel branch is
depthwise/grouped and a low-rank factorization there is not parameter-efficient.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn


class LoRAError(ValueError):
    """Raised when a requested LoRA injection is incompatible with a layer."""


class LoRALinear(nn.Module):
    def __init__(
        self, base: nn.Linear, *, rank: int, alpha: float, dropout: float
    ) -> None:
        super().__init__()
        if rank <= 0 or rank > min(base.in_features, base.out_features):
            raise LoRAError(
                "Linear LoRA rank must be in [1, min(in_features, out_features)]"
            )
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        self.lora_A = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_B = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_B(
            self.lora_A(self.dropout(x))
        )


class LoRAConv1d(nn.Module):
    def __init__(
        self, base: nn.Conv1d, *, rank: int, alpha: float, dropout: float
    ) -> None:
        super().__init__()
        if base.groups != 1:
            raise LoRAError("LoRAConv1d only supports ungrouped Conv1d modules")
        effective_rank = min(int(rank), base.in_channels, base.out_channels)
        if effective_rank <= 0:
            raise LoRAError("Conv1d LoRA rank must be positive")
        self.base = base
        self.rank = effective_rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        self.lora_A = nn.Conv1d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
            padding_mode=base.padding_mode,
        )
        self.lora_B = nn.Conv1d(
            self.rank, base.out_channels, kernel_size=1, bias=False
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_B(
            self.lora_A(self.dropout(x))
        )


class LoRAConvTranspose1d(nn.Module):
    def __init__(
        self,
        base: nn.ConvTranspose1d,
        *,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if base.groups != 1:
            raise LoRAError(
                "LoRAConvTranspose1d only supports ungrouped ConvTranspose1d modules"
            )
        effective_rank = min(int(rank), base.in_channels, base.out_channels)
        if effective_rank <= 0:
            raise LoRAError("ConvTranspose1d LoRA rank must be positive")
        self.base = base
        self.rank = effective_rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        self.lora_A = nn.ConvTranspose1d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            output_padding=base.output_padding,
            groups=1,
            bias=False,
            dilation=base.dilation,
            padding_mode=base.padding_mode,
        )
        self.lora_B = nn.ConvTranspose1d(
            self.rank,
            base.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            output_padding=0,
            groups=1,
            bias=False,
            dilation=1,
            padding_mode="zeros",
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_B(
            self.lora_A(self.dropout(x))
        )


@dataclass(frozen=True)
class LoRAInjectionReport:
    module_names: tuple[str, ...]
    linear_count: int
    conv1d_count: int
    conv_transpose1d_count: int
    skipped_grouped_convolutions: tuple[str, ...]

    @property
    def adapter_count(self) -> int:
        return self.linear_count + self.conv1d_count + self.conv_transpose1d_count

    def to_mapping(self) -> dict[str, Any]:
        return {
            "adapter_count": self.adapter_count,
            "linear_count": self.linear_count,
            "conv1d_count": self.conv1d_count,
            "conv_transpose1d_count": self.conv_transpose1d_count,
            "module_names": list(self.module_names),
            "skipped_grouped_convolutions": list(self.skipped_grouped_convolutions),
        }


def inject_lora(
    module: nn.Module,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.05,
    freeze_base: bool = True,
) -> LoRAInjectionReport:
    """Inject LoRA into Linear and ungrouped 1D convolution layers in-place."""
    if rank <= 0:
        raise LoRAError("rank must be positive")
    if alpha <= 0:
        raise LoRAError("alpha must be positive")
    if not 0.0 <= dropout < 1.0:
        raise LoRAError("dropout must lie in [0, 1)")

    if freeze_base:
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    names: list[str] = []
    skipped: list[str] = []
    counts = {"linear": 0, "conv1d": 0, "conv_transpose1d": 0}

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = "{}.{}".format(prefix, child_name) if prefix else child_name

            if isinstance(child, (LoRALinear, LoRAConv1d, LoRAConvTranspose1d)):
                continue

            if isinstance(child, nn.Linear):
                wrapped: nn.Module = LoRALinear(
                    child, rank=rank, alpha=alpha, dropout=dropout
                )
                counts["linear"] += 1
            elif isinstance(child, nn.ConvTranspose1d):
                if child.groups != 1:
                    skipped.append(full_name)
                    continue
                wrapped = LoRAConvTranspose1d(
                    child, rank=rank, alpha=alpha, dropout=dropout
                )
                counts["conv_transpose1d"] += 1
            elif isinstance(child, nn.Conv1d):
                if child.groups != 1:
                    skipped.append(full_name)
                    continue
                wrapped = LoRAConv1d(
                    child, rank=rank, alpha=alpha, dropout=dropout
                )
                counts["conv1d"] += 1
            else:
                visit(child, full_name)
                continue

            setattr(parent, child_name, wrapped)
            names.append(full_name)

    visit(module)
    if not names:
        raise LoRAError("No supported Linear/Conv1d modules were found for LoRA")
    return LoRAInjectionReport(
        module_names=tuple(names),
        linear_count=counts["linear"],
        conv1d_count=counts["conv1d"],
        conv_transpose1d_count=counts["conv_transpose1d"],
        skipped_grouped_convolutions=tuple(skipped),
    )


def trainable_parameters(module: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in module.parameters() if parameter.requires_grad]


def trainable_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return only trainable parameters, detached and moved to CPU."""
    return {
        name: parameter.detach().cpu().contiguous()
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    }


def load_trainable_state_dict(
    module: nn.Module, state: dict[str, torch.Tensor]
) -> None:
    """Load an adapter-only state dict after rebuilding the same LoRA topology."""
    expected = {
        name: parameter
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    }
    if set(state) != set(expected):
        raise LoRAError(
            "adapter parameter names differ (missing={}, extra={})".format(
                sorted(set(expected) - set(state)),
                sorted(set(state) - set(expected)),
            )
        )
    for name, parameter in expected.items():
        value = state[name]
        if tuple(value.shape) != tuple(parameter.shape):
            raise LoRAError(
                "adapter tensor {} has shape {}, expected {}".format(
                    name, tuple(value.shape), tuple(parameter.shape)
                )
            )
        parameter.data.copy_(value.to(device=parameter.device, dtype=parameter.dtype))


__all__ = [
    "LoRAConv1d",
    "LoRAConvTranspose1d",
    "LoRAError",
    "LoRAInjectionReport",
    "LoRALinear",
    "inject_lora",
    "load_trainable_state_dict",
    "trainable_parameters",
    "trainable_state_dict",
]

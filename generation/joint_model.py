"""Joint VAE + compositional Rectified Flow model for handwriting IMU."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from lrf_imu.models.flow import sine_time_embedding


class JointModelError(ValueError):
    """Raised when a joint VAE/Flow batch violates the model contract."""


class SubjectCharacterFlow(nn.Module):
    """Reuse the pretrained Flow U-Net with Subject + Character conditions.

    The upstream four-class Activity embedding is intentionally not used:
    REALDISP activity IDs do not correspond to handwriting character labels.
    The original U-Net trunk, time embedding, and pretrained convolutional
    parameters are retained. New zero-initialized embeddings are added to the
    time embedding before the original U-Net input projection.
    """

    def __init__(
        self,
        unet: nn.Module,
        *,
        num_subjects: int,
        num_characters: int,
    ) -> None:
        super().__init__()
        if num_subjects <= 0 or num_characters <= 0:
            raise JointModelError("subject and character counts must be positive")
        if not hasattr(unet, "model_ch"):
            raise JointModelError("the supplied Flow U-Net has no model_ch attribute")
        if not hasattr(unet, "in_ch"):
            raise JointModelError("the supplied Flow U-Net has no in_ch attribute")

        self.unet = unet
        width = int(unet.model_ch)
        self.subject_embedding = nn.Embedding(int(num_subjects), width)
        self.character_embedding = nn.Embedding(int(num_characters), width)
        nn.init.zeros_(self.subject_embedding.weight)
        nn.init.zeros_(self.character_embedding.weight)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        subject_ids: torch.Tensor,
        character_ids: torch.Tensor,
    ) -> torch.Tensor:
        if z_t.ndim != 3:
            raise JointModelError("Flow input must have shape [batch, latent_channels, time]")
        batch_size = int(z_t.shape[0])
        if z_t.shape[1] != int(self.unet.in_ch):
            raise JointModelError(
                "latent channels {} do not match Flow U-Net {}".format(
                    z_t.shape[1], self.unet.in_ch
                )
            )

        times = torch.as_tensor(t, device=z_t.device, dtype=torch.float32).reshape(-1)
        if times.numel() == 1 and batch_size != 1:
            times = times.expand(batch_size)
        if times.numel() != batch_size:
            raise JointModelError("t must contain one value per batch item")
        if not torch.isfinite(times).all() or torch.any(times < 0.0) or torch.any(times > 1.0):
            raise JointModelError("normalized Flow time must be finite and lie in [0, 1]")

        subject = torch.as_tensor(
            subject_ids, device=z_t.device, dtype=torch.long
        ).reshape(-1)
        character = torch.as_tensor(
            character_ids, device=z_t.device, dtype=torch.long
        ).reshape(-1)
        if subject.numel() != batch_size or character.numel() != batch_size:
            raise JointModelError(
                "subject_ids and character_ids must each contain one ID per batch item"
            )
        if torch.any(subject < 0) or torch.any(subject >= self.subject_embedding.num_embeddings):
            raise JointModelError("subject ID is outside the configured embedding table")
        if torch.any(character < 0) or torch.any(
            character >= self.character_embedding.num_embeddings
        ):
            raise JointModelError("character ID is outside the configured embedding table")

        # Preserve the upstream convention: the U-Net receives 1000 * t.
        source_times = times * 1000.0
        embedding = self.unet.time_embed(
            sine_time_embedding(source_times, int(self.unet.model_ch))
        )
        embedding = (
            embedding
            + self.subject_embedding(subject)
            + self.character_embedding(character)
        )
        hidden = self.unet.input_proj(z_t) + embedding.unsqueeze(-1)

        skips = []
        for conv, down in zip(self.unet.enc_convs, self.unet.downs):
            hidden = conv(hidden)
            hidden, skip = down(hidden)
            skips.append(skip)

        hidden = self.unet.bottle_conv(hidden)
        hidden = self.unet.bottle_resblock(hidden)
        for up in self.unet.ups:
            hidden = up(hidden, skips.pop())
        return self.unet.out_proj(hidden)


class JointLoRAModel(nn.Module):
    """A VAE and a Subject–Character-conditioned Flow model trained together."""

    def __init__(
        self,
        vae: nn.Module,
        flow_unet: nn.Module,
        *,
        num_subjects: int,
        num_characters: int,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.flow = SubjectCharacterFlow(
            flow_unet,
            num_subjects=num_subjects,
            num_characters=num_characters,
        )

    def forward_vae(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return reconstruction, posterior mean, and log-variance with gradients."""
        return self.vae(x, deterministic=True)

    def forward_flow(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        subject_ids: torch.Tensor,
        character_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.flow(z_t, t, subject_ids, character_ids)


__all__ = ["JointLoRAModel", "JointModelError", "SubjectCharacterFlow"]

from __future__ import annotations

import unittest

import torch
from torch import nn

from generation.dataset import downsample_valid_mask
from generation.joint_model import JointLoRAModel, SubjectCharacterFlow
from generation.lora import (
    LoRAConv1d,
    LoRAConvTranspose1d,
    inject_lora,
)
from generation.train_joint import compute_joint_losses
from lrf_imu.models.flow import LatentDiffusionUNet1D
from lrf_imu.models.vae import LatentVAE1D


class LoRAWrapperTests(unittest.TestCase):
    def test_conv1d_adapter_starts_as_identity_and_trains(self) -> None:
        torch.manual_seed(1)
        base = nn.Conv1d(6, 12, kernel_size=5, padding=2)
        x = torch.randn(2, 6, 32)
        expected = base(x).detach()
        wrapped = LoRAConv1d(base, rank=2, alpha=4, dropout=0.0)

        torch.testing.assert_close(wrapped(x), expected, rtol=0, atol=0)
        self.assertFalse(wrapped.base.weight.requires_grad)
        self.assertTrue(wrapped.lora_A.weight.requires_grad)
        self.assertTrue(wrapped.lora_B.weight.requires_grad)

        wrapped(x).square().mean().backward()
        self.assertIsNotNone(wrapped.lora_B.weight.grad)
        self.assertGreater(float(wrapped.lora_B.weight.grad.abs().sum()), 0.0)

    def test_conv_transpose_adapter_preserves_output_geometry(self) -> None:
        torch.manual_seed(2)
        base = nn.ConvTranspose1d(8, 6, kernel_size=4, stride=2, padding=1)
        x = torch.randn(2, 8, 16)
        expected = base(x).detach()
        wrapped = LoRAConvTranspose1d(base, rank=2, alpha=4, dropout=0.0)

        actual = wrapped(x)
        self.assertEqual(actual.shape, expected.shape)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_injection_freezes_base_and_skips_grouped_convolution(self) -> None:
        module = nn.Sequential(
            nn.Conv1d(4, 8, kernel_size=3, padding=1),
            nn.Conv1d(8, 8, kernel_size=31, padding=15, groups=8),
            nn.Linear(8, 8),
        )
        report = inject_lora(module, rank=2, alpha=4, dropout=0.0)
        self.assertEqual(report.conv1d_count, 1)
        self.assertEqual(report.linear_count, 1)
        self.assertEqual(report.conv_transpose1d_count, 0)
        self.assertEqual(report.skipped_grouped_convolutions, ("1",))
        self.assertFalse(module[0].base.weight.requires_grad)
        self.assertFalse(module[2].base.weight.requires_grad)
        self.assertFalse(module[1].weight.requires_grad)


class JointConditionTests(unittest.TestCase):
    def test_subject_and_character_conditioning_changes_flow_output(self) -> None:
        torch.manual_seed(3)
        unet = LatentDiffusionUNet1D(
            in_ch=48,
            model_ch=8,
            channel_mult=(1, 2),
            num_classes=4,
        )
        inject_lora(unet, rank=2, alpha=4, dropout=0.0)
        model = SubjectCharacterFlow(unet, num_subjects=2, num_characters=3)
        model.eval()

        z_t = torch.randn(2, 48, 4)
        times = torch.tensor([0.2, 0.7])
        subjects = torch.tensor([0, 1])
        characters = torch.tensor([1, 2])

        with torch.no_grad():
            initial = model(z_t, times, subjects, characters)
            model.subject_embedding.weight[0, 0] = 0.5
            changed = model(z_t, times, subjects, characters)

        self.assertEqual(initial.shape, z_t.shape)
        self.assertFalse(torch.allclose(initial[0], changed[0]))


class JointGradientTests(unittest.TestCase):
    def _build_model(self) -> JointLoRAModel:
        vae = LatentVAE1D(in_ch=6, z_ch=48, hidden=16, down_levels=2)
        flow = LatentDiffusionUNet1D(
            in_ch=48,
            model_ch=8,
            channel_mult=(1, 2),
            num_classes=4,
        )
        inject_lora(vae, rank=2, alpha=4, dropout=0.0)
        inject_lora(flow, rank=2, alpha=4, dropout=0.0)
        return JointLoRAModel(
            vae,
            flow,
            num_subjects=2,
            num_characters=3,
        )

    def _batch(self) -> dict[str, torch.Tensor]:
        torch.manual_seed(4)
        point_mask = torch.zeros(2, 16, dtype=torch.bool)
        point_mask[0, :12] = True
        point_mask[1, :] = True
        return {
            "signal": torch.randn(2, 6, 16),
            "mask": point_mask,
            "latent_mask": downsample_valid_mask(point_mask, factor=4),
            "subject_index": torch.tensor([0, 1]),
            "character_index": torch.tensor([1, 2]),
        }

    def test_flow_loss_backpropagates_into_vae_encoder_lora(self) -> None:
        model = self._build_model()
        batch = self._batch()
        losses = compute_joint_losses(
            model,
            batch,
            beta=0.04,
            l1_weight=0.1,
            l2_weight=0.5,
            vae_loss_weight=1.0,
            flow_loss_weight=1.0,
        )
        losses["flow"].backward()

        encoder_gradients = [
            parameter.grad
            for name, parameter in model.vae.named_parameters()
            if "enc_" in name or "downs." in name or "mu_head" in name
            if parameter.requires_grad
        ]
        flow_gradients = [
            parameter.grad
            for parameter in model.flow.unet.parameters()
            if parameter.requires_grad
        ]
        self.assertTrue(
            any(
                gradient is not None and float(gradient.abs().sum()) > 0
                for gradient in encoder_gradients
            ),
            "Flow Matching loss did not reach the VAE encoder LoRA parameters",
        )
        self.assertTrue(
            any(
                gradient is not None and float(gradient.abs().sum()) > 0
                for gradient in flow_gradients
            ),
            "Flow Matching loss did not reach the Flow LoRA parameters",
        )

    def test_joint_loss_updates_vae_decoder_and_condition_embeddings(self) -> None:
        model = self._build_model()
        batch = self._batch()
        losses = compute_joint_losses(
            model,
            batch,
            beta=0.04,
            l1_weight=0.1,
            l2_weight=0.5,
            vae_loss_weight=1.0,
            flow_loss_weight=1.0,
        )
        losses["total"].backward()

        decoder_gradients = [
            parameter.grad
            for name, parameter in model.vae.named_parameters()
            if ("dec_in" in name or "ups." in name or "dec_out" in name)
            and parameter.requires_grad
        ]
        self.assertTrue(
            any(
                gradient is not None and float(gradient.abs().sum()) > 0
                for gradient in decoder_gradients
            )
        )
        self.assertIsNotNone(model.flow.subject_embedding.weight.grad)
        self.assertIsNotNone(model.flow.character_embedding.weight.grad)


if __name__ == "__main__":
    unittest.main()

"""Drop-in teacher backbones for the ablation requested by reviewer #2 (point 3).

Every class here exposes exactly the same contract as ``models.teacher.Teacher``::

    forward(lrhs, pan) -> (hrhs, fea_D0, fea_D1, fea_D2, fea_D3,
                           fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid)

with

    lrhs  (B, C,  LR,  LR)      low-resolution hyperspectral cube
    pan   (B, 1,  PAN, PAN)     panchromatic image, PAN == 4 * LR
    hrhs  (B, C,  PAN, PAN)     fused output, matching the GT resolution

so ``teacher_trainer.py`` / ``teacher_main.py`` can train any of them without
changes. Only the backbone differs between runs; the LRHS 4x upsampling, the
PAN concatenation and the L1 objective are identical, which keeps the
comparison fair.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones.swinir_backbone import SwinIR
from models.backbones.restormer_backbone import Restormer


class _FusionTeacherBase(nn.Module):
    """Shared plumbing: LRHS upsampling + PAN concat + 9-tuple output."""

    def __init__(self, config, feat_ch=192):
        super().__init__()
        self.config = config
        self.s_c = config.data.spectral_bands
        self.feat_ch = feat_ch
        # projects backbone features to a fixed width so the distillation
        # losses (which expect the RCAN feature shapes) keep working
        self.feat_proj = nn.Conv2d(feat_ch, feat_ch, kernel_size=1)

    def _prepare(self, lrhs, pan):
        # LRHS -> PAN resolution (4x), then concat with PAN  [B, 192, H, W]
        lrhs_up = F.interpolate(lrhs, size=pan.shape[-2:], mode="bicubic", align_corners=False)
        return torch.cat([lrhs_up, pan], dim=1)

    def _features(self, feat):
        """Build the 9-tuple tail from one backbone feature map."""
        feat = self.feat_proj(feat)
        # RCAN exposes a coarse-to-fine decoder pyramid; for the Transformer
        # backbones we expose the same map at every tap so the tuple length
        # and spatial layout match exactly.
        return (feat, feat, feat, feat, feat, feat, feat, feat)


class TeacherSwinIR(_FusionTeacherBase):
    """SwinIR teacher (window-based Transformer backbone)."""

    def __init__(self, config):
        # sizing knobs, overridable from config.model.*
        m = config.model
        embed_dim = int(getattr(m, "swinir_embed_dim", 180))
        depths = list(getattr(m, "swinir_depths", [6, 6, 6, 6]))
        num_heads = list(getattr(m, "swinir_num_heads", [6, 6, 6, 6]))
        window_size = int(getattr(m, "swinir_window_size", 8))
        mlp_ratio = float(getattr(m, "swinir_mlp_ratio", 2.0))
        drop_path = float(getattr(m, "swinir_drop_path", 0.0))

        super().__init__(config, feat_ch=embed_dim)
        self.backbone = SwinIR(
            img_size=int(getattr(m, "image_size", 64)),
            patch_size=1,
            in_chans=config.data.spectral_bands + 1,
            out_chans=config.data.spectral_bands,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path,
            upsampler="",
            resi_connection="1conv",
        )

    def forward(self, lrhs, pan):
        x = self._prepare(lrhs, pan)
        # replicate SwinIR's no-upsampling forward path once, reusing the
        # deep feature map for both the output and the distillation taps
        x_first = self.backbone.conv_first(x)
        feat = self.backbone.conv_after_body(self.backbone.forward_features(x_first)) + x_first
        hrhs = self.backbone.conv_in_proj(x) + self.backbone.conv_last(feat)
        return (hrhs,) + self._features(feat)


class TeacherRestormer(_FusionTeacherBase):
    """Restormer teacher (U-shaped Transformer with MDTA + GDFN)."""

    def __init__(self, config):
        m = config.model
        dim = int(getattr(m, "restormer_dim", 48))
        num_blocks = list(getattr(m, "restormer_num_blocks", [4, 6, 6, 8]))
        num_heads = list(getattr(m, "restormer_num_heads", [1, 2, 4, 8]))
        ffn_expansion = float(getattr(m, "restormer_ffn_expansion", 2.66))
        ln_type = str(getattr(m, "restormer_ln_type", "WithBias"))

        super().__init__(config, feat_ch=dim * 2)  # decoder-level1 output width
        self.backbone = Restormer(
            in_chans=config.data.spectral_bands + 1,
            out_chans=config.data.spectral_bands,
            dim=dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            ffn_expansion_factor=ffn_expansion,
            LayerNorm_type=ln_type,
        )

    def forward(self, lrhs, pan):
        x = self._prepare(lrhs, pan)
        b = self.backbone
        # unroll Restormer's forward once so the final decoder feature can be
        # reused as the distillation tap instead of running the net twice
        enc1 = b.encoder_level1(b.patch_embed(x))
        enc2 = b.encoder_level2(b.down1_2(enc1))
        enc3 = b.encoder_level3(b.down2_3(enc2))
        lat = b.latent(b.down3_4(enc3))
        dec3 = b.decoder_level3(b.reduce_chan_level3(b.up4_3(lat)) + enc3)
        dec2 = b.decoder_level2(b.reduce_chan_level2(b.up3_2(dec3)) + enc2)
        dec1 = b.decoder_level1(b.up2_1(dec2) + b.reduce_enc1(enc1))
        hrhs = b.output(dec1)
        return (hrhs,) + self._features(dec1)


def build_teacher(config, kind: str = "rcan"):
    """Factory used by the trainer; ``kind`` comes from ``--teacher``."""
    kind = (kind or "rcan").lower()
    if kind in ("rcan", "default", "ours"):
        from models.teacher import Teacher
        return Teacher(config)
    if kind == "swinir":
        return TeacherSwinIR(config)
    if kind == "restormer":
        return TeacherRestormer(config)
    raise ValueError(f"unknown teacher backbone: {kind}")

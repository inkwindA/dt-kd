"""Restormer backbone (U-shaped Transformer with MDTA + GDFN).

Self-contained PyTorch implementation of the architecture used in
"Restormer: Efficient Transformer for High-Resolution Image Restoration"
(Zamir et al., CVPR 2022), adapted for hyperspectral pansharpening:

    input  (B, in_chans, H, W)  ->  output (B, out_chans, H, W)

No external dependencies beyond torch. Used as a drop-in alternative teacher
backbone so the RCAN teacher can be swapped for a Transformer teacher under an
identical training protocol.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# normalization / feed-forward
# ---------------------------------------------------------------------------
def to_3d(x):
    return x.flatten(2).transpose(1, 2)


def to_4d(x, h, w):
    return x.transpose(1, 2).reshape(x.shape[0], -1, h, w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(self.normalized_shape))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type="WithBias"):
        super().__init__()
        self.body = (
            BiasFree_LayerNorm(dim)
            if LayerNorm_type == "BiasFree"
            else WithBias_LayerNorm(dim)
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class FeedForward(nn.Module):
    """Gated-Dconv feed-forward network (GDFN)."""

    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden * 2, hidden * 2, kernel_size=3, padding=1,
            groups=hidden * 2, bias=bias,
        )
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    """Multi-Dconv head transposed attention (MDTA)."""

    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=bias
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(b, self.num_heads, -1, h * w)
        k = k.reshape(b, self.num_heads, -1, h * w)
        v = v.reshape(b, self.num_heads, -1, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # attention across channels (C x C), not across pixels
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = out.reshape(b, c, h, w)
        return self.project_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# sampling / embedding
# ---------------------------------------------------------------------------
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(
            in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias
        )

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat, bias=False):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=bias),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat, bias=False):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 4, kernel_size=3, stride=1, padding=1, bias=bias),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


def _make_level(dim, num_blocks, num_heads, ffn_expansion, bias, ln_type):
    return nn.Sequential(
        *[
            TransformerBlock(dim, num_heads, ffn_expansion, bias, ln_type)
            for _ in range(num_blocks)
        ]
    )


class Restormer(nn.Module):
    """Restormer adapted for 192 -> 191 channel pansharpening fusion.

    Args:
        in_chans:  input channels (LRHS upsampled + PAN concatenated)
        out_chans: output channels (spectral bands)
        dim:       base channel width
        num_blocks: transformer blocks per encoder level
        num_heads: attention heads per level
        ffn_expansion_factor: GDFN hidden ratio
        bias:      use conv bias
        LayerNorm_type: "WithBias" or "BiasFree"
    """

    def __init__(
        self,
        in_chans=192,
        out_chans=191,
        dim=48,
        num_blocks=(4, 6, 6, 8),
        num_heads=(1, 2, 4, 8),
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="WithBias",
        **kwargs,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans

        self.patch_embed = OverlapPatchEmbed(in_chans, dim, bias)

        # encoder
        self.encoder_level1 = _make_level(dim, num_blocks[0], num_heads[0], ffn_expansion_factor, bias, LayerNorm_type)
        self.down1_2 = Downsample(dim, bias)
        self.encoder_level2 = _make_level(dim * 2, num_blocks[1], num_heads[1], ffn_expansion_factor, bias, LayerNorm_type)
        self.down2_3 = Downsample(dim * 2, bias)
        self.encoder_level3 = _make_level(dim * 4, num_blocks[2], num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)
        self.down3_4 = Downsample(dim * 4, bias)
        self.latent = _make_level(dim * 8, num_blocks[3], num_heads[3], ffn_expansion_factor, bias, LayerNorm_type)

        # decoder
        self.up4_3 = Upsample(dim * 8, bias)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = _make_level(dim * 4, num_blocks[2], num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)

        self.up3_2 = Upsample(dim * 4, bias)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = _make_level(dim * 2, num_blocks[1], num_heads[1], ffn_expansion_factor, bias, LayerNorm_type)

        self.up2_1 = Upsample(dim * 2, bias)
        # encoder-level1 is narrow (dim) while the decoder level is 2*dim, so a
        # 1x1 projection keeps the skip connection shape-compatible
        self.reduce_enc1 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level1 = _make_level(dim * 2, num_blocks[0], num_heads[0], ffn_expansion_factor, bias, LayerNorm_type)

        self.output = nn.Conv2d(dim * 2, out_chans, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        # encoder
        enc1 = self.encoder_level1(self.patch_embed(x))
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))

        # bottleneck
        lat = self.latent(self.down3_4(enc3))

        # decoder
        dec3 = self.decoder_level3(self.reduce_chan_level3(self.up4_3(lat)) + enc3)
        dec2 = self.decoder_level2(self.reduce_chan_level2(self.up3_2(dec3)) + enc2)
        dec1 = self.decoder_level1(self.up2_1(dec2) + self.reduce_enc1(enc1))

        return self.output(dec1)

    def forward_features(self, x):
        """Return the bottleneck feature (useful for distillation hooks)."""
        enc1 = self.encoder_level1(self.patch_embed(x))
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))
        return self.latent(self.down3_4(enc3))

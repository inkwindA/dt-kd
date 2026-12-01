import math

import kornia
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

#MobileNetV3 Block
###############################################################################


class hswish(nn.Module):
    def __init__(self, inplace=True):
        super(hswish, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        f = nn.functional.relu6(x + 3., inplace=self.inplace) / 6.
        return x * f


class hsigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(hsigmoid, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        f = nn.functional.relu6(x + 3., inplace=self.inplace) / 6.
        return f


class SeModule(nn.Module):
    def __init__(self, in_channels, se_ratio=0.25):
        super(SeModule, self).__init__()
        self.se_reduce = nn.Conv2d(in_channels, int(in_channels * se_ratio), kernel_size=1, stride=1, padding=0)
        self.se_expand = nn.Conv2d(int(in_channels * se_ratio), in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        s = nn.functional.adaptive_avg_pool2d(x, 1)
        s = self.se_expand(nn.functional.relu(self.se_reduce(s), inplace=True))
        return x * s.sigmoid()


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups=16):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = hswish()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SqueezeExcitation(nn.Module):
    def __init__(self, in_channel, out_channel, reduction=4):
        super(SqueezeExcitation, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channel, out_channel // reduction, kernel_size=1, stride=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(out_channel // reduction, out_channel, kernel_size=1, stride=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.pool(x)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return out


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, use_se=True):
        super(ResidualBlock, self).__init__()
        self.conv1 = ConvBlock(in_channels, out_channels, kernel_size, stride, kernel_size // 2)
        self.conv2 = ConvBlock(out_channels, out_channels, kernel_size, 1, kernel_size // 2)
        self.use_se = use_se
        if use_se:
            self.se = SqueezeExcitation(out_channels, out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        if self.use_se:
            out = out * self.se(out)
        out += self.shortcut(x)
        out = nn.functional.relu(out, inplace=True)
        return out

######################################################################################################

def nonlinearity(x):
    # swish
    return x * torch.sigmoid(x)

def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)

def upsample(x, h, w):
    return F.interpolate(x, size=[h, w], mode='bicubic', align_corners=True)


class Downsample(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            # no asymmetric padding in torch conv, must do it ourselves
            self.conv = torch.nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x):
        if self.with_conv:
            pad = (0, 1, 0, 1)
            x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.conv(x)
        else:
            x = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2)
        return x

class Upsample(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = torch.nn.Conv2d(in_channels,
                                        in_channels,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x):
        x = torch.nn.functional.interpolate(
            x, scale_factor=2.0, mode="nearest")
        if self.with_conv:
            x = self.conv(x)
        return x


class SimpleAttn(nn.Module):
    def __init__(self, dim, num_heads=8):
        super(SimpleAttn, self).__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        # 可学习 Q
        self.q = nn.Parameter(torch.randn(1, num_heads, 1, dim // num_heads))

        # K, V 线性投影
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        """
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape
        N = H * W  # token 数

        # 展开空间维度
        x_flat = x.flatten(2).transpose(1, 2)  # (B, N, C)

        # 得到 K, V
        kv = self.kv(x_flat)  # (B, N, 2*C)
        k, v = kv.chunk(2, dim=-1)  # (B, N, C), (B, N, C)

        # 多头分割
        k = k.view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # (B, heads, N, d)
        v = v.view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # (B, heads, N, d)

        # Q 复制到 batch
        q = self.q.repeat(B, 1, 1, 1)  # (B, heads, 1, d)

        # 注意力
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, 1, N)
        attn = attn.softmax(dim=-1)

        out = attn @ v  # (B, heads, 1, d)
        out = out.transpose(1, 2).reshape(B, 1, C)  # (B, 1, C)

        # 投影
        out = self.proj(out)  # (B, 1, C)

        # 广播回原图大小
        out = out.transpose(1, 2).reshape(B, C, 1, 1)
        out = out.expand(B, C, H, W)  # (B, C, H, W)

        return out

# 两个可学习权重
class HybridAttnBlock(nn.Module):
    def __init__(self, dim, num_heads=4, q_size=5):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.q_size = q_size
        self.scale = (dim // num_heads) ** -0.5

        self.norm = Normalize(dim)

        # ---------------- 局部分支 ---------------- #
        self.q_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(q_size),  # (B,C,q,q)
            nn.Conv2d(dim, dim, 1),        # (B,C,q,q)
        )
        self.kv_local = nn.Conv2d(dim, dim * 2, 1)  # (B,2C,H,W)
        self.proj_local = nn.Conv2d(dim, dim, 1)

        # ---------------- 全局分支 ---------------- #
        # 改为动态生成 Q
        self.q_global_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # [B,C,1,1]
            nn.Conv2d(dim, dim, 1),   # [B,C,1,1]
        )
        self.kv_global = nn.Linear(dim, dim * 2)
        self.proj_global = nn.Linear(dim, dim)

        # ---------------- 融合 ---------------- #
        self.fuse = nn.Conv2d(dim * 2, dim, 1)

    def forward(self, x):
        """
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape
        h_ = self.norm(x)

        # ===== 局部分支 ===== #
        q_weights = self.q_generator(h_).mean(0, keepdim=True)  # [1,C,q,q]
        q_weights = q_weights.permute(1, 0, 2, 3)               # [C,1,q,q]

        kv = self.kv_local(h_)
        k_local, v_local = kv.chunk(2, dim=1)

        attn_map = F.conv2d(
            k_local, q_weights, groups=C, padding=self.q_size // 2
        )
        attn_map = torch.sigmoid(attn_map)

        out_local = self.proj_local(v_local * attn_map)

        # ===== 全局分支 ===== #
        x_flat = h_.flatten(2).transpose(1, 2)  # [B,HW,C]
        kv = self.kv_global(x_flat)
        k, v = kv.chunk(2, dim=-1)

        k = k.view(B, -1, self.num_heads, C // self.num_heads).transpose(1, 2)
        v = v.view(B, -1, self.num_heads, C // self.num_heads).transpose(1, 2)

        # 动态生成 Q
        q_global = self.q_global_generator(h_)   # [B,C,1,1]
        q_global = q_global.view(B, self.num_heads, 1, C // self.num_heads)

        attn = (q_global @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out_global = (attn @ v)
        out_global = out_global.transpose(1, 2).reshape(B, 1, C)
        out_global = self.proj_global(out_global)
        out_global = out_global.reshape(B, C, 1, 1).expand(B, C, H, W)

        # ===== 融合 ===== #
        out = torch.cat([out_local, out_global], dim=1)
        out = self.fuse(out)

        return x + out

class ResnetBlock(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, conv_shortcut=False,
                 dropout):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)

        self.norm2 = nn.BatchNorm2d(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = torch.nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
            else:
                self.nin_shortcut = torch.nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        h = x
        h = self.norm1(h)
        h = self.relu1(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = self.relu2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x + h

class ResAttnBlock(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, dropout):
        super().__init__()
        self.res = ResidualBlock(in_channels, out_channels, 3, 1, False)
        self.attn = HybridAttnBlock(out_channels)

    def forward(self, x):
        x = self.res(x)
        x = self.attn(x)
        return x

class UNF(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UNF, self).__init__()
        # self.filter0=nn.Conv2d(in_channels,in_channels,kernel_size=3,padding=1,groups=in_channels,bias=False)
        self.up1 = Upsample(in_channels, with_conv=True)
        self.filter1 = nn.Conv2d(in_channels,in_channels,kernel_size=5,padding=2)
        self.up2 = Upsample(in_channels, with_conv=True)
        self.filter2 = nn.Conv2d(in_channels,out_channels,kernel_size=7,padding=3)

    def forward(self, x, out_hw=None):
        # x1 = self.res1(x)
        x = self.filter1(self.up1(x))
        if out_hw is not None and x.shape[-1] * 2 != out_hw:
            # adapt the fusion stage to a non-4x scale (e.g. 6x PRISMA data)
            x = nn.functional.interpolate(
                x, size=(out_hw // 2, out_hw // 2), mode="bicubic", align_corners=True)
        x = self.filter2(self.up2(x))
        return x

# class Encoder_LHRS(nn.Module):
#     def __init__(self, in_channels, channels):
#         super(Encoder_LHRS, self).__init__()
#
#         self.conv_start = UNF(in_channels, channels)
#         self.RB1 = ResidualBlock(channels, channels, 3, 1, False)
#         self.RB2 = ResidualBlock(channels, channels, 3, 1, True)
#         self.RB3 = ResidualBlock(channels, channels, 3, 1, False)
#         self.RB4 = ResidualBlock(channels, channels, 3, 1, True)
#
#         self.conv_end = torch.nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
#
#     def forward(self, lrhs):
#         fea = self.conv_start(lrhs)
#
#         fea = self.RB1(fea)
#         res1 = fea
#         fea = self.RB2(fea)
#         fea1 = fea
#
#         fea = self.RB3(fea)
#         fea = self.RB4(fea + res1)
#
#         fea = self.conv_end(fea)
#         return fea1, fea

class Encoder_LHRS(nn.Module):
    def __init__(self, in_channels, channels):
        super(Encoder_LHRS, self).__init__()

        self.conv_start = UNF(in_channels, channels)
        self.RB1 = ResidualBlock(channels, channels, 3, 1, False)
        self.RB2 = ResidualBlock(channels, channels, 3, 1, True)
        self.RB3 = ResidualBlock(channels, channels, 3, 1, False)
        self.RB4 = ResidualBlock(channels, channels, 3, 1, True)
        self.RB5 = ResidualBlock(channels, channels, 3, 1, False)
        self.RB6 = ResidualBlock(channels, channels, 3, 1, True)
        self.RB7 = ResidualBlock(channels, channels, 3, 1, False)
        self.RB8 = ResidualBlock(channels, channels, 3, 1, True)

        self.conv_end = torch.nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, lrhs, out_hw=None):
        fea = self.conv_start(lrhs, out_hw)

        fea = self.RB1(fea)
        res1 = fea
        fea = self.RB2(fea)
        fea1 = fea

        fea = self.RB3(fea)
        res2 = fea
        fea = self.RB4(fea + res1)
        fea2 = fea

        fea = self.RB5(fea)
        res3 = fea
        fea = self.RB6(fea + res2)
        fea3 = fea

        fea = self.RB7(fea)
        fea = self.RB8(fea + res3)

        fea = self.conv_end(fea)

        return fea1, fea2, fea3, fea


# class Encoder_PAN(nn.Module):
#     def __init__(self, in_channels, channels):
#         super(Encoder_PAN, self).__init__()
#
#         self.conv_start = torch.nn.Conv2d(in_channels, channels, kernel_size=3, stride=1, padding=1)
#
#         self.RB1 = ResidualBlock(channels, channels, 3, 1, False)
#         self.RB2 = ResidualBlock(channels, channels, 3, 1, True)
#         self.RB3 = ResidualBlock(channels, channels, 3, 1, False)
#         self.RB4 = ResidualBlock(channels, channels, 3, 1, True)
#
#         self.conv_end = torch.nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
#
#     def forward(self, pan):
#         fea = self.conv_start(pan)
#
#         fea = self.RB1(fea)
#         res1 = fea
#         fea = self.RB2(fea)
#         fea1 = fea
#
#         fea = self.RB3(fea)
#         fea = self.RB4(fea + res1)
#
#         fea = self.conv_end(fea)
#         return fea1, fea


class Encoder_PAN(nn.Module):
    def __init__(self, in_channels, channels):
        super(Encoder_PAN, self).__init__()

        self.conv_start = torch.nn.Conv2d(in_channels, channels, kernel_size=3, stride=1, padding=1)

        self.RB1 = ResidualBlock(channels, channels, 3, 1, False)
        self.RB2 = ResidualBlock(channels, channels, 3, 1, True)
        self.RB3 = ResidualBlock(channels, channels, 3, 1, False)
        self.RB4 = ResidualBlock(channels, channels, 3, 1, True)
        self.RB5 = ResidualBlock(channels, channels, 3, 1, False)
        self.RB6 = ResidualBlock(channels, channels, 3, 1, True)
        self.RB7 = ResidualBlock(channels, channels, 3, 1, False)
        self.RB8 = ResidualBlock(channels, channels, 3, 1, True)

        self.conv_end = torch.nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, pan):
        fea = self.conv_start(pan)

        fea = self.RB1(fea)
        res1 = fea
        fea = self.RB2(fea)
        fea1 = fea

        fea = self.RB3(fea)
        res2 = fea
        fea = self.RB4(fea + res1)
        fea2 = fea

        fea = self.RB5(fea)
        res3 = fea
        fea = self.RB6(fea + res2)
        fea3 = fea

        fea = self.RB7(fea)
        fea = self.RB8(fea + res3)

        fea = self.conv_end(fea)

        return fea1, fea2, fea3, fea

class Decoder(nn.Module):
    def __init__(self, channels, out_channels):
        super(Decoder, self).__init__()

        self.RB01 = ResidualBlock(channels, channels, 3, 1, False)
        self.RB02 = ResidualBlock(channels, channels, 3, 1, True)

        self.RB03 = ResidualBlock(channels * 2, channels * 2, 3, 1, False)
        self.RB04 = ResidualBlock(channels * 2, channels * 2, 3, 1, True)

        self.RB05 = ResidualBlock(channels * 3, channels * 3, 3, 1, False)
        self.RB06 = ResidualBlock(channels * 3, channels * 3, 3, 1, True)

        self.RB07 = ResidualBlock(channels * 4, channels * 4, 3, 1, False)
        self.RB08 = ResidualBlock(channels * 4, channels * 4, 3, 1, True)

        self.conv_end = torch.nn.Conv2d(channels * 4, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, fuse1, fuse2, fuse3, fuse):
        fea = self.RB01(fuse)
        fea = self.RB02(fea)
        fea_D0 = fea

        fea = self.RB03(torch.cat([fea, fuse3], dim=1))
        fea = self.RB04(fea)
        fea_D1 = fea

        fea = self.RB05(torch.cat([fea, fuse2], dim=1))
        fea = self.RB06(fea)
        fea_D2 = fea

        fea = self.RB07(torch.cat([fea, fuse1], dim=1))
        fea = self.RB08(fea)
        fea_D3 = fea

        hrhs = self.conv_end(fea)
        return hrhs, fea_D0, fea_D1, fea_D2, fea_D3

class Middle(nn.Module):
    def __init__(self, channels):
        super(Middle, self).__init__()

        self.mid1 = ResAttnBlock(in_channels=channels * 2, out_channels=channels, dropout=0)
        self.mid2 = ResAttnBlock(in_channels=channels * 2, out_channels=channels, dropout=0)
        self.mid3 = ResAttnBlock(in_channels=channels * 2, out_channels=channels, dropout=0)
        self.mid4 = ResAttnBlock(in_channels=channels * 2, out_channels=channels, dropout=0)

    def forward(self, fea_LRHS1, fea_LRHS2, fea_LRHS3, fea_LRHS, fea_PAN1, fea_PAN2, fea_PAN3, fea_PAN):
        fuse1 = self.mid1(torch.cat([fea_LRHS1, fea_PAN1], dim=1))
        fuse2 = self.mid2(torch.cat([fea_LRHS2, fea_PAN2], dim=1))
        fuse3 = self.mid3(torch.cat([fea_LRHS3, fea_PAN3], dim=1))
        fuse = self.mid4(torch.cat([fea_LRHS, fea_PAN], dim=1))
        return fuse1, fuse2, fuse3, fuse


class Student(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch = config.model.ch
        spectral_channle = config.data.spectral_bands

        self.ch = ch
        self.s_c = spectral_channle
        self.E_LRHS = Encoder_LHRS(self.s_c, self.ch)
        self.E_PAN = Encoder_PAN(1, self.ch)
        self.mid = Middle(self.ch)
        self.D = Decoder(self.ch, self.s_c)

    def forward(self, lrhs, pan):
        _, _, M, N = pan.shape
        fea_LRHS1, fea_LRHS2, fea_LRHS3, fea_LRHS = self.E_LRHS(lrhs, out_hw=(M if M == N else None))
        fea_PAN1, fea_PAN2, fea_PAN3, fea_PAN = self.E_PAN(pan)
        fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid = self.mid(fea_LRHS1, fea_LRHS2, fea_LRHS3, fea_LRHS, fea_PAN1, fea_PAN2, fea_PAN3, fea_PAN)
        hrhs, fea_D0, fea_D1, fea_D2, fea_D3 = self.D(fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid)
        return hrhs, fea_D0, fea_D1, fea_D2, fea_D3, fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid
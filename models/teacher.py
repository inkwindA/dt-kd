import math

import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F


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

class UNF(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UNF, self).__init__()
        # self.filter0=nn.Conv2d(in_channels,in_channels,kernel_size=3,padding=1,groups=in_channels,bias=False)
        self.up1 = Upsample(in_channels, with_conv=True)
        self.filter1 = nn.Conv2d(in_channels,in_channels,kernel_size=5,padding=2)
        # self.spectral_1=Spectral_enhance(in_channels)
        self.up2 = Upsample(in_channels, with_conv=True)
        self.filter2 = nn.Conv2d(in_channels,out_channels,kernel_size=7,padding=3)
        # self.spectral_2=Spectral_enhance(in_channels)

    def forward(self, x):
        # x1 = self.res1(x)
        x = self.filter1(self.up1(x))
        x = self.filter2(self.up2(x))
        return x

class ChannelAttention(nn.Module):
    def __init__(self, num_features, reduction):
        super(ChannelAttention, self).__init__()
        self.module = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_features, num_features // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features // reduction, num_features, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.module(x)

class RCAB(nn.Module):
    def __init__(self, num_features, reduction):
        super(RCAB, self).__init__()
        self.module = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            ChannelAttention(num_features, reduction)
        )

    def forward(self, x):
        return x + self.module(x)

class RG(nn.Module):
    def __init__(self, num_features, num_rcab, reduction):
        super(RG, self).__init__()
        self.module = [RCAB(num_features, reduction) for _ in range(num_rcab)]
        self.module.append(nn.Conv2d(num_features, num_features, kernel_size=3, padding=1))
        self.module = nn.Sequential(*self.module)

    def forward(self, x):
        return x + self.module(x)


class AttnBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv2d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b, c, h, w = q.shape
        q = q.reshape(b, c, h * w)
        q = q.permute(0, 2, 1)  # b,hw,c
        k = k.reshape(b, c, h * w)  # b,c,hw
        w_ = torch.bmm(q, k)  # b,hw,hw    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        w_ = w_ * (int(c) ** (-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = v.reshape(b, c, h * w)
        w_ = w_.permute(0, 2, 1)  # b,hw,hw (first hw of k, second of q)
        # b, c,hw (hw of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]
        h_ = torch.bmm(v, w_)
        h_ = h_.reshape(b, c, h, w)

        h_ = self.proj_out(h_)

        return x + h_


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

class ResAttnBlock(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, dropout):
        super().__init__()
        self.res = ResnetBlock(in_channels=in_channels, out_channels=out_channels, dropout=dropout)
        self.attn = HybridAttnBlock(out_channels)

    def forward(self, x):
        x = self.res(x)
        x = self.attn(x)
        return x

class Encoder_LHRS(nn.Module):
    def __init__(self, in_channels, channels):
        super(Encoder_LHRS, self).__init__()

        self.conv_start = UNF(in_channels, channels)

        self.RG1 = RG(channels, 5, 16)
        self.RG2 = RG(channels, 5, 16)
        self.RG3 = RG(channels, 5, 16)
        self.RG4 = RG(channels, 5, 16)
        self.RG5 = RG(channels, 5, 16)
        self.RG6 = RG(channels, 5, 16)
        self.RG7 = RG(channels, 5, 16)
        self.RG8 = RG(channels, 5, 16)

        self.conv_end = torch.nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, lrhs):
        fea = self.conv_start(lrhs)

        fea = self.RG1(fea)
        res1 = fea
        fea = self.RG2(fea)
        fea1 = fea

        fea = self.RG3(fea)
        res2 = fea
        fea = self.RG4(fea + res1)
        fea2 = fea

        fea = self.RG5(fea)
        res3 = fea
        fea = self.RG6(fea + res2)
        fea3 = fea

        fea = self.RG7(fea)
        fea = self.RG8(fea + res3)

        fea = self.conv_end(fea)

        return fea1, fea2, fea3, fea

class Encoder_PAN(nn.Module):
    def __init__(self, in_channels, channels):
        super(Encoder_PAN, self).__init__()

        self.conv_start = torch.nn.Conv2d(in_channels, channels , kernel_size=3, stride=1, padding=1)

        self.RG1 = RG(channels, 5, 16)
        self.RG2 = RG(channels, 5, 16)
        self.RG3 = RG(channels, 5, 16)
        self.RG4 = RG(channels, 5, 16)
        self.RG5 = RG(channels, 5, 16)
        self.RG6 = RG(channels, 5, 16)
        self.RG7 = RG(channels, 5, 16)
        self.RG8 = RG(channels, 5, 16)

        self.conv_end = torch.nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, pan):
        fea = self.conv_start(pan)

        fea = self.RG1(fea)
        res1 = fea
        fea = self.RG2(fea)
        fea1 = fea

        fea = self.RG3(fea)
        res2 = fea
        fea = self.RG4(fea + res1)
        fea2 = fea

        fea = self.RG5(fea)
        res3 = fea
        fea = self.RG6(fea + res2)
        fea3 = fea

        fea = self.RG7(fea)
        fea = self.RG8(fea + res3)

        fea = self.conv_end(fea)

        return fea1, fea2, fea3, fea

class Decoder(nn.Module):
    def __init__(self, channels, out_channels):
        super(Decoder, self).__init__()

        self.RG01 = RG(channels, 5, 16)
        self.RG02 = RG(channels, 5, 16)

        self.RG03 = RG(channels * 2, 5, 16)
        self.RG04 = RG(channels * 2, 5, 16)

        self.RG05 = RG(channels * 3, 5, 16)
        self.RG06 = RG(channels * 3, 5, 16)

        self.RG07 = RG(channels * 4, 5, 16)
        self.RG08 = RG(channels * 4, 5, 16)

        self.conv_end = torch.nn.Conv2d(channels * 4, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, fuse1, fuse2, fuse3, fuse):
        fea = self.RG01(fuse)
        fea = self.RG02(fea)
        fea_D0 = fea

        fea = self.RG03(torch.cat([fea, fuse3], dim=1))
        fea = self.RG04(fea)
        fea_D1 = fea

        fea = self.RG05(torch.cat([fea, fuse2], dim=1))
        fea = self.RG06(fea)
        fea_D2 = fea

        fea = self.RG07(torch.cat([fea, fuse1], dim=1))
        fea = self.RG08(fea)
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


class Teacher(nn.Module):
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
        fea_LRHS1, fea_LRHS2, fea_LRHS3, fea_LRHS = self.E_LRHS(lrhs)
        fea_PAN1, fea_PAN2, fea_PAN3, fea_PAN = self.E_PAN(pan)
        fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid = self.mid(fea_LRHS1, fea_LRHS2, fea_LRHS3, fea_LRHS, fea_PAN1, fea_PAN2, fea_PAN3, fea_PAN)
        hrhs, fea_D0, fea_D1, fea_D2, fea_D3 = self.D(fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid)
        return hrhs, fea_D0, fea_D1, fea_D2, fea_D3, fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.GELU(),
        )
    def forward(self, x):
        return self.net(x)


class WindowSelfAttention(nn.Module):
    """Simplified window attention block with optional cyclic shift."""
    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 7, shift: bool = False):
        super().__init__()
        self.window_size = window_size
        self.shift = shift
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def _partition(self, x):
        b, c, h, w = x.shape
        pad_h = (self.window_size - h % self.window_size) % self.window_size
        pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, pad_w, 0, pad_h))
        hp, wp = x.shape[-2:]
        x = x.permute(0, 2, 3, 1).contiguous().view(b, hp // self.window_size, self.window_size, wp // self.window_size, self.window_size, c)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.window_size * self.window_size, c)
        return windows, hp, wp, pad_h, pad_w

    def _reverse(self, windows, b, c, hp, wp, pad_h, pad_w):
        x = windows.view(b, hp // self.window_size, wp // self.window_size, self.window_size, self.window_size, c)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, hp, wp, c).permute(0, 3, 1, 2).contiguous()
        if pad_h or pad_w:
            x = x[:, :, :hp - pad_h, :wp - pad_w]
        return x

    def forward(self, x):
        b, c, h, w = x.shape
        if self.shift:
            s = self.window_size // 2
            x = torch.roll(x, shifts=(-s, -s), dims=(2, 3))
        windows, hp, wp, ph, pw = self._partition(x)
        z = self.norm(windows)
        attn_out, _ = self.attn(z, z, z, need_weights=False)
        windows = windows + attn_out
        windows = windows + self.mlp(windows)
        x = self._reverse(windows, b, c, hp, wp, ph, pw)
        if self.shift:
            s = self.window_size // 2
            x = torch.roll(x, shifts=(s, s), dims=(2, 3))
        return x


class WAMaskModule(nn.Module):
    """Region-attention mask that enhances anatomically salient responses."""
    def __init__(self, channels: int):
        super().__init__()
        self.mask = nn.Sequential(nn.Conv2d(channels, channels // 2, 3, padding=1), nn.GELU(), nn.Conv2d(channels // 2, 1, 1), nn.Sigmoid())
    def forward(self, x):
        w = 0.5 + 0.5 * self.mask(x)
        return x * w


class EncoderStage(nn.Module):
    def __init__(self, in_ch, out_ch, heads, window_size):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1) if in_ch != out_ch else nn.Identity()
        self.conv = ConvBlock(out_ch, out_ch)
        self.attn1 = WindowSelfAttention(out_ch, heads, window_size, shift=False)
        self.attn2 = WindowSelfAttention(out_ch, heads, window_size, shift=True)
        self.wa = WAMaskModule(out_ch)
    def forward(self, x):
        x = self.down(x)
        x = self.conv(x)
        x = self.attn1(x)
        x = self.attn2(x)
        return self.wa(x)


class DecoderStage(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class MSWTSegmentationNetwork(nn.Module):
    """MSWT-like multi-task network: segmentation mask + keypoint heatmaps."""
    def __init__(self, img_size=224, in_channels=3, num_classes=1, num_keypoints=7, embed_dim=96, depths=None, num_heads=None, window_size=7, use_wa_mask=True):
        super().__init__()
        c1, c2, c3, c4 = embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8
        heads = num_heads or [3, 6, 12, 24]
        self.stem = ConvBlock(in_channels, c1)
        self.e2 = EncoderStage(c1, c2, heads[1], window_size)
        self.e3 = EncoderStage(c2, c3, heads[2], window_size)
        self.e4 = EncoderStage(c3, c4, heads[3], window_size)
        self.d3 = DecoderStage(c4, c3, c3)
        self.d2 = DecoderStage(c3, c2, c2)
        self.d1 = DecoderStage(c2, c1, c1)
        self.seg_head = nn.Conv2d(c1, num_classes, 1)
        self.kp_head = nn.Conv2d(c1, num_keypoints, 1)

    def forward(self, x):
        s1 = self.stem(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        x = self.d3(s4, s3)
        x = self.d2(x, s2)
        x = self.d1(x, s1)
        seg = self.seg_head(x)
        kp = self.kp_head(x)
        return seg, kp

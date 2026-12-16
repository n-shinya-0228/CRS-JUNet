"""H4: prediction-conditioned fixed class alpha with one shared two-stage backbone."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from .SJNet3_PointNetOnly import (
    RingConv2d, conv_bn_act, ResStage, ASPP, PolarCSWinBlock, LKA, UpBlock, UpBlock2,
)


# IDs 0 and 8 use a provisional global-best fallback, not measured class optima.
CLASS_ALPHA = (
    1.2, 1.0, 1.6, 1.2, 1.6, 1.6, 0.6, 0.8, 1.2, 0.8,
    0.6, 0.8, 1.6, 1.1, 1.6, 1.6, 1.0, 1.6, 1.3, 1.3,
)
GLOBAL_ALPHA = 1.2
ALPHA_MODES = ("global", "hard", "soft")


class ClasswisePointNetLocalContext(nn.Module):
    def __init__(self, channels=16):
        super().__init__()
        self.conv = RingConv2d(channels, channels, kernel_size=3, stride=1, bias=False)
        self.norm = nn.InstanceNorm2d(channels, affine=True)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, mask, alpha_map):
        x = x * mask
        context = self.act(self.norm(self.conv(x)))
        return (x + alpha_map * context) * mask


class SJNet3_PointNetOnly_ClassAlpha(nn.Module):
    """
    Lighter defaults:
      - aspp_out: 384 -> 256
      - swa_blocks: 4 -> 2 fixed (non-shift + shift)
      - swa_heads: 8 -> 4
      - swa_window: (8,16) -> (8,8)
    """
    def __init__(
        self,
        in_channels: int = 17,
        nclasses: int = 20,
        drop: float = 0.5,
        base_ch: int = 48,
        aspp_out: int = 256,
        swa_heads: int = 4,
        swa_window: Tuple[int, int] = (8, 8),
        return_aux: bool = True,
        alpha_mode: str = 'soft',
    ):
        super().__init__()
        if nclasses != len(CLASS_ALPHA):
            raise ValueError("H4 requires the 20 SemanticKITTI learning IDs")
        if alpha_mode not in ALPHA_MODES:
            raise ValueError(f"Unknown alpha_mode: {alpha_mode}")
        self.alpha_mode = alpha_mode
        self.register_buffer("class_alpha", torch.tensor(CLASS_ALPHA, dtype=torch.float32))
        self.return_aux = return_aux
        self.in_channels = int(in_channels)
        self.feature_channels = self.in_channels - 1

        if self.in_channels != 17:
            raise ValueError(
                f"SJNet3_PointNetOnly_ClassAlpha expects 17 channels "
                f"(16 PointNet + 1 mask), got {self.in_channels}"
            )

        assert aspp_out % swa_heads == 0, f"aspp_out({aspp_out}) must be divisible by swa_heads({swa_heads})"

        self.stem_feat = conv_bn_act(self.feature_channels, base_ch, 3, 1, 1)
        self.stem_mask = nn.Sequential(
            conv_bn_act(1, base_ch // 2, 1, 1, 0),
            conv_bn_act(base_ch // 2, base_ch, 3, 1, 1),
            nn.Conv2d(base_ch, base_ch, 1),
        )
        self.gate_scale = nn.Parameter(torch.tensor(1.0))  # learnable

        # encoder
        self.enc1 = ResStage(base_ch, base_ch * 2, num_blocks=2, pool=True, drop=drop)
        self.enc2 = ResStage(base_ch * 2, base_ch * 4, num_blocks=2, pool=True, drop=drop)
        self.enc3 = ResStage(base_ch * 4, base_ch * 8, num_blocks=2, pool=True, drop=drop)
        self.enc4 = ResStage(base_ch * 8, base_ch * 8, num_blocks=2, pool=True, drop=drop)

        # bottleneck
        self.aspp = ASPP(base_ch * 8, aspp_out)

        # ---- lighter SWA: 2 blocks fixed (non-shift + shift) ----
        Wh, Ww = swa_window

        win_r = (Wh , Ww // 2)
        win_a = (Wh // 2, Ww )

        # Polar CSWin
        self.swa = nn.Sequential(
            PolarCSWinBlock(
                aspp_out, 
                window_r=win_r, window_a=win_a,  
                heads=swa_heads, 
                shift_r=(0, 0), shift_a=(0, 0)
            ),
            PolarCSWinBlock(
                aspp_out, 
                window_r=win_r, window_a=win_a,
                heads=swa_heads, 
                shift_r=(win_r[0]//2, win_r[1]//2), 
                shift_a=(win_a[0]//2, win_a[1]//2)
            ),
        )

        self.bottleneck_proj = conv_bn_act(aspp_out, base_ch * 8, 1, 1, 0)
        self.lka = LKA(base_ch * 8, k=7, d=3)

        # decoder
        self.up4 = UpBlock2(base_ch * 8, base_ch * 8, base_ch * 8, drop=drop, swa_heads=swa_heads, window_r=(8, 2), window_a=(2, 8))
        self.up3 = UpBlock2(base_ch * 8, base_ch * 4, base_ch * 4, drop=drop, swa_heads=swa_heads, window_r=(8, 4), window_a=(4, 8))
        self.up2 = UpBlock2(base_ch * 4, base_ch * 2, base_ch * 2, drop=drop, swa_heads=swa_heads, window_r=(32, 8), window_a=(8, 32))
        self.up1 = UpBlock(base_ch * 2, base_ch, base_ch, drop=drop)

        # heads
        self.aux8_head = nn.Conv2d(base_ch * 8, nclasses, 1)
        self.aux4_head = nn.Conv2d(base_ch * 4, nclasses, 1)
        self.aux2_head = nn.Conv2d(base_ch * 2, nclasses, 1)

        self.fuse = conv_bn_act(base_ch, base_ch, 3, 1, 1)
        self.strip_h = nn.Sequential(nn.AdaptiveMaxPool2d((None, 1)), conv_bn_act(base_ch, base_ch, 1, 1, 0))
        self.strip_w = nn.Sequential(nn.AdaptiveMaxPool2d((1, None)), conv_bn_act(base_ch, base_ch, 1, 1, 0))
        self.strip_fuse = conv_bn_act(base_ch * 3, base_ch, 1, 1, 0)

        self.boundary_head = nn.Conv2d(base_ch, 1, 1)
        self.final_logits = nn.Conv2d(base_ch, nclasses, 1)

        # Build after the backbone to preserve its seeded H1 initialization.
        self.local_context = ClasswisePointNetLocalContext(self.feature_channels)

    @torch.no_grad()
    def alpha_from_logits(self, stage1_logits):
        if stage1_logits.ndim != 4 or stage1_logits.shape[1] != len(CLASS_ALPHA):
            raise ValueError("Expected Stage1 logits [B, 20, H, W]")
        if self.alpha_mode == "global":
            return torch.full_like(stage1_logits[:, :1], GLOBAL_ALPHA, dtype=torch.float32)
        if self.alpha_mode == "hard":
            return self.class_alpha[stage1_logits.argmax(dim=1)].unsqueeze(1).detach()
        if self.alpha_mode == "soft":
            probs = torch.softmax(stage1_logits.float(), dim=1)
            return (probs * self.class_alpha.view(1, 20, 1, 1)).sum(dim=1, keepdim=True).detach()
        raise ValueError(f"Unknown alpha_mode: {self.alpha_mode}")

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected input [B, {self.in_channels}, H, W], got {tuple(x.shape)}")
        global_map = torch.full_like(x[:, :1], GLOBAL_ALPHA, dtype=torch.float32)
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            # A no-grad autocast weight cache would also detach Stage2's shared weights.
            with torch.no_grad(), torch.autocast(
                x.device.type, enabled=torch.is_autocast_enabled(x.device.type),
                dtype=torch.get_autocast_dtype(x.device.type), cache_enabled=False,
            ):
                stage1_logits = self._forward_stage(x, global_map)["logits"]
                alpha_map = self.alpha_from_logits(stage1_logits).detach()
        finally:
            # Restore mixed train/eval states exactly, including deliberately frozen layers.
            for module, training in modes:
                module.training = training

        outputs = self._forward_stage(x, alpha_map)
        outputs["stage1_logits"] = stage1_logits
        outputs["alpha_map"] = alpha_map
        return outputs

    def _forward_stage(self, x, alpha_map):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected input [B, {self.in_channels}, H, W], got {tuple(x.shape)}"
            )

        feat_in = x[:, :self.feature_channels, :, :]
        m = x[:, self.feature_channels:self.in_channels, :, :]
        feat_in = self.local_context(feat_in, m, alpha_map)

        # mask-aware gate
        s0 = self.stem_feat(feat_in)              # (B, C, H, W)
        g  = torch.tanh(self.stem_mask(m))        # [-1,1]に制限
        s0 = s0 * (1.0 + g)                       # ゲート（観測=正、欠測=抑制）  ← 改良点

        # encoder-decoder as before
        B, C, H, W = x.shape
        s1 = self.enc1(s0)  
        s2 = self.enc2(s1)  
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)  
        b = self.aspp(s4) 
        b = self.bottleneck_proj(b)
        b = self.lka(b)
        d4 = self.up4(b, s3)
        d3 = self.up3(d4, s2)
        d2 = self.up2(d3, s1)
        d1 = self.up1(d2, s0)

        aux8 = F.interpolate(self.aux8_head(s4), size=(H, W), mode="bilinear", align_corners=False)
        aux4 = F.interpolate(self.aux4_head(d3), size=(H, W), mode="bilinear", align_corners=False)
        aux2 = F.interpolate(self.aux2_head(d2), size=(H, W), mode="bilinear", align_corners=False)

        feat = self.fuse(d1)
        sh = F.interpolate(self.strip_h(feat), size=(H, W), mode="bilinear", align_corners=False)
        sw = F.interpolate(self.strip_w(feat), size=(H, W), mode="bilinear", align_corners=False)
        feat = self.strip_fuse(torch.cat([feat, sh, sw], dim=1))

        boundary = F.interpolate(self.boundary_head(feat), size=(H, W), mode="bilinear", align_corners=False)
        logits = self.final_logits(feat)
        return {"logits": logits, "aux2": aux2, "aux4": aux4, "aux8": aux8, "boundary": boundary}

"""C.2 PN-only input path. Trunk and Local3 are from lab commit 396385a5."""
import torch
from torch import nn
import torch.nn.functional as F

from .SJNet3_PointNet import SJNet3_PointNet, RingConv2d


class PointNetLocal3(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            RingConv2d(16, 16, kernel_size=3, bias=False),
            nn.InstanceNorm2d(16, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, point_base, alpha=1.0):
        return point_base + alpha * self.local(point_base)




class SJNet3_C2_PointNetOnly(SJNet3_PointNet):
    def __init__(self, in_channels=17, nclasses=20, drop=0.3):
        if in_channels != 17:
            raise ValueError("Expected 17 channels")
        # Construct the common JunNet trunk; replace the inherited input projection.
        super().__init__(in_channels=24, nclasses=nclasses, drop=drop)
        self.in_channels = 17
        self.feature_channels = 16
        self.point_stem = nn.Sequential(nn.Conv2d(16, 16, 1, bias=False),
                                        nn.InstanceNorm2d(16, affine=True), nn.ReLU(inplace=True))
        self.stem_feat = nn.Sequential(RingConv2d(16, 48, 3, bias=False),
                                       nn.InstanceNorm2d(48, affine=True), nn.ReLU(inplace=True))
        self.point_context = PointNetLocal3()

    def forward(self, x):
        return self._forward_alpha(x, 1.0)

    @torch.no_grad()
    def inference_alpha(self, x, alpha):
        if self.training:
            raise ValueError("External alpha requires evaluation mode")
        return self._forward_alpha(x, alpha)

    def _forward_alpha(self, x, alpha):
        if x.ndim != 4 or x.shape[1] != 17:
            raise ValueError("Expected [B,17,H,W]")
        point, m = x[:, :16], x[:, 16:17]
        point_base = self.point_stem(point)
        point_local = self.point_context(point_base, alpha)
        s0 = self.stem_feat(point_local)
        g = torch.tanh(self.stem_mask(m))
        s0 = s0 * (1.0 + g)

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

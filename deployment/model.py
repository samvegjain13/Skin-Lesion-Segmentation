"""Original EBSF-Net model classes extracted verbatim from the research notebook."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNReLU(nn.Module):
    """Standard Convolution -> Batch Normalization -> ReLU block."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class EncoderStage(nn.Module):
    """
    Hierarchical Encoder Stage consisting of two sequential 3x3 Conv-BN-ReLU layers.
    Preserves input spatial resolution; downsampling is handled by MaxPool2d.
    """
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = ConvBNReLU(out_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class LMDCBottleneck(nn.Module):
    """
    Lightweight Multi-scale Dilated Convolution (LMDC) Bottleneck.

    Captures multi-scale contextual features with varied receptive fields using parallel
    depthwise convolutions with dilation rates r=1, r=2, r=4, plus a 1x1 identity projection branch.
    Outputs 384 feature channels with residual gradient pathway.
    """
    def __init__(self, in_ch: int = 192, out_ch: int = 384):
        super().__init__()
        mid_ch = in_ch // 2  # 96 channels per branch for high computational efficiency

        # Branch 0: 1x1 Pointwise projection
        self.branch0 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        # Branch 1: Depthwise 3x3 with dilation rate r=1
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, dilation=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        # Branch 2: Depthwise 3x3 with dilation rate r=2
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=2, dilation=2, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        # Branch 3: Depthwise 3x3 with dilation rate r=4
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=4, dilation=4, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        # 1x1 Pointwise fusion: 4 * 96 = 384 -> out_ch (384)
        total_branch_ch = 4 * mid_ch
        self.fusion = nn.Sequential(
            nn.Conv2d(total_branch_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

        # Residual shortcut
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        b0 = self.branch0(x)
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        fused = torch.cat([b0, b1, b2, b3], dim=1)
        out = self.fusion(fused)
        return self.relu(out + res)

class EBSFBlock(nn.Module):
    """
    Edge-Boundary Spatial Feature (EBSF) Fusion Block.

    Computes spatial boundary attention from channel-pooled encoder and decoder maps,
    residuals modulates encoder features, and projects the concatenated representation.
    """
    def __init__(self, enc_ch: int, dec_ch: int, out_ch: int):
        super().__init__()
        # 2D spatial attention convolution (kernel 7x7 captures regional boundary context)
        self.edge_attn = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        # Pointwise fusion
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(enc_ch + dec_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, f_enc: torch.Tensor, f_dec: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([f_enc, f_dec], dim=1)
        avg_pool = torch.mean(combined, dim=1, keepdim=True)
        max_pool, _ = torch.max(combined, dim=1, keepdim=True)
        spatial_pool = torch.cat([avg_pool, max_pool], dim=1)  # [B, 2, H, W]

        # Spatial boundary attention in [0, 1]
        attn = self.edge_attn(spatial_pool)  # [B, 1, H, W]

        # Modulate encoder features
        f_enc_modulated = f_enc * (1.0 + attn)

        # Concatenate and fuse
        fused = torch.cat([f_enc_modulated, f_dec], dim=1)
        return self.fusion_conv(fused)

class DSConv(nn.Module):
    """Depthwise Separable Convolution (Depthwise 3x3 -> Pointwise 1x1)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False)
        self.bn_dw = nn.BatchNorm2d(in_ch)
        self.relu_dw = nn.ReLU(inplace=True)

        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_ch)
        self.relu_pw = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.bn_dw(x)
        x = self.relu_dw(x)

        x = self.pointwise(x)
        x = self.bn_pw(x)
        x = self.relu_pw(x)
        return x

class DSConvBlock(nn.Module):
    """Dual Depthwise Separable Convolution Block for decoder feature refinement."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.dsconv1 = DSConv(in_ch, out_ch)
        self.dsconv2 = DSConv(out_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dsconv1(x)
        x = self.dsconv2(x)
        return x

class DecoderStage(nn.Module):
    """
    Complete Decoder Stage:
    1. 2x Bilinear Upsampling + 1x1 Conv projection
    2. EBSF Skip-Fusion with corresponding encoder stage
    3. Dual DSConvBlock feature refinement
    """
    def __init__(self, in_dec_ch: int, enc_skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(in_dec_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.ebsf = EBSFBlock(enc_ch=enc_skip_ch, dec_ch=out_ch, out_ch=out_ch)
        self.dsconv = DSConvBlock(in_ch=out_ch, out_ch=out_ch)

    def forward(self, x_dec: torch.Tensor, x_enc: torch.Tensor) -> torch.Tensor:
        x_up = self.up(x_dec)
        x_fused = self.ebsf(x_enc, x_up)
        return self.dsconv(x_fused)

class SkinLesionSegmentationNet(nn.Module):
    """
    Skin Lesion Segmentation U-Net Architecture with:
    - 4-Stage Hierarchical Encoder (E1-E4) with channels: 24 -> 48 -> 96 -> 192
    - Lightweight Multi-scale Dilated Convolution (LMDC) Bottleneck: 384 channels at 16x16
    - 4-Stage Decoder with Bilinear Upsampling, EBSF Skip-Fusion, and DSConv refinement
    - Final 1x1 Convolution with Sigmoid activation producing binary probability map [B, 1, 256, 256]

    Args:
        in_channels (int): Input image channels (default 3 for RGB dermoscopy).
        num_classes (int): Segmentation output channels (default 1 for binary lesion mask).
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 1):
        super().__init__()

        # ── Encoder Path ──────────────────────────────────────────────────────
        self.e1 = EncoderStage(in_channels, 24)       # [B, 24, 256, 256]
        self.pool1 = nn.MaxPool2d(2, 2)               # -> [B, 24, 128, 128]

        self.e2 = EncoderStage(24, 48)                # [B, 48, 128, 128]
        self.pool2 = nn.MaxPool2d(2, 2)               # -> [B, 48, 64, 64]

        self.e3 = EncoderStage(48, 96)                # [B, 96, 64, 64]
        self.pool3 = nn.MaxPool2d(2, 2)               # -> [B, 96, 32, 32]

        self.e4 = EncoderStage(96, 192)               # [B, 192, 32, 32]
        self.pool4 = nn.MaxPool2d(2, 2)               # -> [B, 192, 16, 16]

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.bottleneck = LMDCBottleneck(192, 384)    # [B, 384, 16, 16]

        # ── Decoder Path with EBSF & DSConv ───────────────────────────────────
        # Stage 4: 16x16 (384) -> Up to 32x32, fuses with E4 (192) -> out 192
        self.d4 = DecoderStage(in_dec_ch=384, enc_skip_ch=192, out_ch=192)

        # Stage 3: 32x32 (192) -> Up to 64x64, fuses with E3 (96) -> out 96
        self.d3 = DecoderStage(in_dec_ch=192, enc_skip_ch=96, out_ch=96)

        # Stage 2: 64x64 (96) -> Up to 128x128, fuses with E2 (48) -> out 48
        self.d2 = DecoderStage(in_dec_ch=96, enc_skip_ch=48, out_ch=48)

        # Stage 1: 128x128 (48) -> Up to 256x256, fuses with E1 (24) -> out 24
        self.d1 = DecoderStage(in_dec_ch=48, enc_skip_ch=24, out_ch=24)

        # ── Output Head ───────────────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Conv2d(24, num_classes, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder Feature Extraction
        x_e1 = self.e1(x)              # [B, 24, 256, 256]
        p1   = self.pool1(x_e1)        # [B, 24, 128, 128]

        x_e2 = self.e2(p1)             # [B, 48, 128, 128]
        p2   = self.pool2(x_e2)        # [B, 48, 64, 64]

        x_e3 = self.e3(p2)             # [B, 96, 64, 64]
        p3   = self.pool3(x_e3)        # [B, 96, 32, 32]

        x_e4 = self.e4(p3)             # [B, 192, 32, 32]
        p4   = self.pool4(x_e4)        # [B, 192, 16, 16]

        # Multi-scale Dilated Bottleneck
        bn = self.bottleneck(p4)       # [B, 384, 16, 16]

        # Progressive Decoder with EBSF Skip Fusion & DSConv Refinement
        x_d4 = self.d4(bn, x_e4)       # [B, 192, 32, 32]
        x_d3 = self.d3(x_d4, x_e3)     # [B, 96, 64, 64]
        x_d2 = self.d2(x_d3, x_e2)     # [B, 48, 128, 128]
        x_d1 = self.d1(x_d2, x_e1)     # [B, 24, 256, 256]

        # Pixel-wise Probability Output
        out = self.head(x_d1)          # [B, 1, 256, 256]
        return out

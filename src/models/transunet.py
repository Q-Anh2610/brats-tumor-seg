"""TransUNet R50–ViT-B/16: encoder timm, decoder U-Net với ba CNN skip."""

from __future__ import annotations

import timm
import torch
from torch import nn
from torch.nn import functional as F

ENCODER_NAME = "vit_base_r50_s16_224.orig_in21k"


class ConvBlock(nn.Sequential):
    """Hai convolution 3x3 + BatchNorm + ReLU cho một tầng decoder."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )


class TransUNet(nn.Module):
    """Ảnh [B,4,224,224] -> logits WT [B,1,224,224], không sigmoid."""

    def __init__(self, pretrained: bool = True, in_channels: int = 4,
                 classes: int = 1, image_size: int = 224) -> None:
        super().__init__()
        if (in_channels, classes, image_size) != (4, 1, 224):
            raise ValueError("Giao thức v1.1 yêu cầu 4 kênh, 1 lớp WT, ảnh 224x224")
        self.encoder = timm.create_model(
            ENCODER_NAME, pretrained=pretrained, in_chans=in_channels,
            num_classes=0, img_size=image_size, pos_drop_rate=0.1,
            proj_drop_rate=0.1, attn_drop_rate=0.0,
        )
        # TransUNet dùng 196 patch token, bỏ CLS và vị trí CLS của backbone phân loại.
        prefix = self.encoder.num_prefix_tokens
        self.encoder.pos_embed = nn.Parameter(self.encoder.pos_embed[:, prefix:].detach().clone())
        self.encoder.cls_token = None
        self.encoder.num_prefix_tokens = 0
        for block in self.encoder.blocks:
            block.attn.proj_drop.p = 0.0
        # timm tự chuyển trọng số conv RGB sang 4 kênh; không thêm chuẩn hóa RGB.
        backbone = self.encoder.patch_embed.backbone
        if not hasattr(backbone.stem, "pool") or len(backbone.stages) != 3:
            raise RuntimeError("Cấu trúc timm không khớp R50–ViT-B/16 đã kiểm tra")
        if self.encoder.embed_dim != 768:
            raise RuntimeError("TransUNet này yêu cầu ViT-B, hidden size 768")
        self.conv_more = nn.Sequential(
            nn.Conv2d(768, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        self.decoder = nn.ModuleList([
            ConvBlock(512 + 512, 256),  # 14 -> 28, skip CNN 512 kênh
            ConvBlock(256 + 256, 128),  # 28 -> 56, skip CNN 256 kênh
            ConvBlock(128 + 64, 64),    # 56 -> 112, skip stem 64 kênh
            ConvBlock(64, 16),         # 112 -> 224
        ])
        self.segmentation_head = nn.Conv2d(16, classes, 3, padding=1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Chạy CNN/ViT một lần; trả bottleneck và ba skip cho decoder."""
        if x.ndim != 4 or tuple(x.shape[1:]) != (4, 224, 224):
            raise ValueError("Đầu vào phải có shape [B,4,224,224]")
        backbone = self.encoder.patch_embed.backbone
        root = None
        # Lấy skip stem trước max-pool để giữ kích thước 112x112.
        for name, layer in backbone.stem.named_children():
            if name == "pool":
                root = x
            x = layer(x)
        stages = []
        for stage in backbone.stages:
            x = stage(x)
            stages.append(x)
        x = backbone.norm(x)
        x = self.encoder.patch_embed.proj(x)
        h, w = x.shape[-2:]
        tokens = x.flatten(2).transpose(1, 2)
        # Cùng thứ tự với VisionTransformer.forward_features của timm.
        tokens = self.encoder._pos_embed(tokens)
        tokens = self.encoder.patch_drop(tokens)
        tokens = self.encoder.norm_pre(tokens)
        tokens = self.encoder.blocks(tokens)
        tokens = self.encoder.norm(tokens)
        patches = tokens[:, self.encoder.num_prefix_tokens:]
        if patches.shape[1] != h * w or root is None:
            raise RuntimeError("Số token hoặc skip không khớp lưới ảnh")
        encoded = patches.transpose(1, 2).reshape(x.shape[0], 768, h, w)
        return encoded, [stages[1], stages[0], root]

    def decode(self, encoded: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        x = self.conv_more(encoded)
        for i, block in enumerate(self.decoder):
            size = skips[i].shape[-2:] if i < 3 else (224, 224)
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)
            if i < 3:
                x = torch.cat([x, skips[i]], dim=1)
            x = block(x)
        return self.segmentation_head(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded, skips = self.encode(x)
        return self.decode(encoded, skips)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dự đoán và lấy vector 768 chiều, dùng cho phân tích domain shift."""
        encoded, skips = self.encode(x)
        features = F.adaptive_avg_pool2d(encoded, 1).flatten(1)
        return self.decode(encoded, skips), features


def build_transunet(in_channels: int = 4, classes: int = 1,
                   pretrained: bool = True, image_size: int = 224) -> nn.Module:
    return TransUNet(pretrained, in_channels, classes, image_size)

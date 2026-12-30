"""SegFormer-B0 2D cho WT, cùng giao diện tensor với U-Net++ của nhóm."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerModel, SegformerForSemanticSegmentation


class SegFormerB0WT(nn.Module):
    """Encoder MiT-B0 ImageNet, decoder WT mới; không chuẩn hóa RGB lần nữa."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        # Khóa kiến trúc B0 để nạp checkpoint mà không cần tải encoder lần nữa.
        cfg = SegformerConfig(
            num_channels=4, num_labels=1,
            depths=[2, 2, 2, 2], hidden_sizes=[32, 64, 160, 256],
            sr_ratios=[8, 4, 2, 1], patch_sizes=[7, 3, 3, 3],
            strides=[4, 2, 2, 2], num_attention_heads=[1, 2, 5, 8],
            mlp_ratios=[4, 4, 4, 4], decoder_hidden_size=256,
            id2label={0: 'WT'}, label2id={'WT': 0},
        )
        self.network = SegformerForSemanticSegmentation(cfg)
        if pretrained:
            encoder, info = SegformerModel.from_pretrained(
                'nvidia/mit-b0', output_loading_info=True,
            )
            if info.get('missing_keys') or info.get('mismatched_keys'):
                raise RuntimeError(f'Incomplete pretrained encoder load: {info}')
            old = encoder.encoder.patch_embeddings[0].proj
            new = nn.Conv2d(4, old.out_channels, old.kernel_size,
                            stride=old.stride, padding=old.padding,
                            bias=old.bias is not None)
            with torch.no_grad():
                # Khởi tạo đối xứng 4 kênh MRI từ trung bình RGB, hệ số 3/4.
                new.weight.copy_(old.weight.mean(1, keepdim=True).repeat(1, 4, 1, 1) * 0.75)
                if old.bias is not None:
                    new.bias.copy_(old.bias)
            encoder.encoder.patch_embeddings[0].proj = new
            encoder.config.num_channels = 4
            self.network.segformer = encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError('Expected [batch, 4, height, width] MRI input')
        logits = self.network(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)


def build_segformer_b0(
    in_channels: int = 4,
    classes: int = 1,
    pretrained: bool = True,
) -> nn.Module:
    """Xuất logits [B, 1, H, W]; sigmoid/ngưỡng nằm trong pipeline train/predict."""
    if in_channels != 4 or classes != 1:
        raise ValueError('This experiment uses four MRI channels and binary WT only')
    return SegFormerB0WT(pretrained=pretrained)

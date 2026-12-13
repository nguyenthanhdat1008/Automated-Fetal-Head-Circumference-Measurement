import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet101, ResNet101_Weights


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


class ASPP(nn.Module):
    def __init__(self, in_channels=2048, out_channels=256, rates=(6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([
            ConvBNReLU(in_channels, out_channels, kernel_size=1),
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rates[0],
                          dilation=rates[0], bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rates[1],
                          dilation=rates[1], bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rates[2],
                          dilation=rates[2], bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
            )
        ])
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNReLU(in_channels, out_channels, kernel_size=1)
        )
        self.project = ConvBNReLU(out_channels * 5, out_channels, kernel_size=1)

    def forward(self, x):
        size = x.shape[-2:]
        features = [branch(x) for branch in self.branches]
        pooled = self.global_pool(x)
        pooled = F.interpolate(pooled, size=size, mode="bilinear", align_corners=False)
        return self.project(torch.cat(features + [pooled], dim=1))


class FullScaleFusion(nn.Module):
    """UNet3+ style fusion: chuẩn hóa mọi feature map về cùng kích thước."""
    def __init__(self, encoder_channels, aspp_channels=256, out_channels=256):
        super().__init__()
        self.encoder_proj = nn.ModuleList([
            ConvBNReLU(ch, out_channels, kernel_size=3) for ch in encoder_channels
        ])
        self.aspp_proj = ConvBNReLU(aspp_channels, out_channels, kernel_size=3)
        self.fuse = nn.Sequential(
            ConvBNReLU(out_channels * (len(encoder_channels) + 1), out_channels),
            ConvBNReLU(out_channels, out_channels)
        )

    def forward(self, encoder_features, aspp_feature, target_size):
        fused = []
        for feature, projection in zip(encoder_features, self.encoder_proj):
            feature = F.interpolate(feature, size=target_size,
                                    mode="bilinear", align_corners=False)
            fused.append(projection(feature))

        aspp_feature = F.interpolate(aspp_feature, size=target_size,
                                     mode="bilinear", align_corners=False)
        fused.append(self.aspp_proj(aspp_feature))
        return self.fuse(torch.cat(fused, dim=1))


class HybridDeepLabUNet3Plus(nn.Module):
    def __init__(self, num_classes=1, pretrained=True):
        super().__init__()

        weights = ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet101(weights=weights)

        # Giữ nguyên stem 3 kênh của ResNet101 (ImageNet).
        # Ảnh siêu âm grayscale được dataset.py đọc thành RGB 3 kênh.
        self.stem = backbone.conv1

        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1   # 256 channels, 1/4
        self.layer2 = backbone.layer2   # 512 channels, 1/8
        self.layer3 = backbone.layer3   # 1024 channels, 1/16
        self.layer4 = backbone.layer4   # 2048 channels, 1/32

        self.aspp = ASPP(2048, 256)
        encoder_channels = [256, 512, 1024, 2048]

        # Mỗi decoder tầng nhận toàn bộ encoder features + ASPP feature
        self.decoder16 = FullScaleFusion(encoder_channels, 256, 256)
        self.decoder8 = FullScaleFusion(encoder_channels, 256, 256)
        self.decoder4 = FullScaleFusion(encoder_channels, 256, 256)
        self.decoder2 = FullScaleFusion(encoder_channels, 256, 256)

        self.head = nn.Sequential(
            ConvBNReLU(256, 128),
            nn.Conv2d(128, num_classes, kernel_size=1)
        )

    def forward(self, x):
        input_size = x.shape[-2:]

        x = self.relu(self.bn1(self.stem(x)))
        x = self.maxpool(x)
        e1 = self.layer1(x)
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)

        aspp = self.aspp(e4)
        features = [e1, e2, e3, e4]

        d16 = self.decoder16(features, aspp, e3.shape[-2:])
        d8 = self.decoder8(features, aspp, e2.shape[-2:])
        d4 = self.decoder4(features, aspp, e1.shape[-2:])
        d2 = self.decoder2(features, aspp, (input_size[0] // 2, input_size[1] // 2))

        logits = self.head(d2)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
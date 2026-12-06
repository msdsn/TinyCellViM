import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tinyvim

"""The three encoders of the study, each giving four feature maps at strides 4 / 8 / 16 / 32:
  tinyvim_s        TinyViM-S (Mamba-style hybrid), authors' ImageNet weights (1000 epochs)
  convnextv2_pico  ConvNeXt V2-Pico, official FCMAE + ImageNet-1k fine-tuned EMA weights
  resnet18         torchvision ResNet-18, ImageNet weights (the HoVer-Net encoder family)"""

TINYVIM = {"tinyvim_s": ((48, 64, 168, 224), (3, 3, 9, 6))}
CONVNEXTV2 = {"convnextv2_pico": ((64, 128, 256, 512), (2, 2, 6, 2))}
FILES = {"tinyvim_s": "tinyvim_s_1000e.pth", "convnextv2_pico": "convnextv2_pico_1k_224_ema.pt"}


class LayerNorm2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.weight.shape, self.weight, self.bias, 1e-6).permute(0, 3, 1, 2)


class GRN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        xf = x.float()
        gx = torch.norm(xf, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return (self.gamma * (xf * nx) + self.beta + xf).to(x.dtype)


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        y = self.dwconv(x).permute(0, 2, 3, 1)
        y = self.pwconv2(self.grn(self.act(self.pwconv1(self.norm(y)))))
        return x + y.permute(0, 3, 1, 2)


class ConvNeXtV2(nn.Module):

    def __init__(self, widths, depths):
        super().__init__()
        w = widths
        self.downsample_layers = nn.ModuleList([nn.Sequential(nn.Conv2d(3, w[0], 4, stride=4), LayerNorm2d(w[0]))])
        self.downsample_layers.extend(nn.Sequential(LayerNorm2d(w[i]), nn.Conv2d(w[i], w[i + 1], 2, stride=2)) for i in range(3))
        self.stages = nn.ModuleList([nn.Sequential(*[ConvNeXtV2Block(w[i]) for _ in range(depths[i])]) for i in range(4)])
        self.out_norms = nn.ModuleList([LayerNorm2d(c) for c in w])
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        outs = []
        for down, stage, norm in zip(self.downsample_layers, self.stages, self.out_norms):
            x = stage(down(x))
            outs.append(norm(x))
        return outs


def load(m, path, fresh):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v for k, v in sd.get("model", sd).items() if not k.startswith(("head.", "dist_head.", "norm."))}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if unexpected or any(not k.startswith(fresh) for k in missing):
        raise KeyError(f"{path}: missing {missing}, unexpected {unexpected}")


class ResNetEnc(nn.Module):
    ARCH, WEIGHTS = "resnet18", "IMAGENET1K_V1"

    def __init__(self, pretrained):
        super().__init__()
        import torchvision
        r = getattr(torchvision.models, self.ARCH)(weights=self.WEIGHTS if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4

    def forward(self, x):
        x = self.stem(x)
        outs = []
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
            outs.append(x)
        return outs


class ResNet18Enc(ResNetEnc):
    ARCH, WEIGHTS = "resnet18", "IMAGENET1K_V1"


TORCHVISION = {"resnet18": (ResNet18Enc, (64, 128, 256, 512))}


def build_encoder(name, pretrained):
    if name in TORCHVISION:
        cls, widths = TORCHVISION[name]
        return cls(bool(pretrained)), widths
    path = os.path.join(pretrained, FILES[name]) if pretrained else None
    if name in CONVNEXTV2:
        m = ConvNeXtV2(*CONVNEXTV2[name])
        if path:
            load(m, path, "out_norms.")
        return m, CONVNEXTV2[name][0]
    widths = TINYVIM[name][0]
    m = tinyvim.TinyViM(*TINYVIM[name])
    if path:
        load(m, path, ("norm0.", "norm2.", "norm4.", "norm6."))
    return m, widths

import torch
import torch.nn as nn
import torch.nn.functional as F


def gn_groups(channels):
    for g in range(min(8, channels), 0, -1):
        if channels % g == 0:
            return g


class PreActResBlock(nn.Module):
    def __init__(self, ch_in, ch_out=None):
        super().__init__()
        ch_out = ch_out or ch_in
        self.norm1 = nn.GroupNorm(gn_groups(ch_in), ch_in)
        self.conv1 = nn.Conv2d(ch_in, ch_out, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(gn_groups(ch_out), ch_out)
        self.conv2 = nn.Conv2d(ch_out, ch_out, 3, padding=1, bias=False)
        self.act = nn.GELU()
        self.skip = nn.Conv2d(ch_in, ch_out, 1, bias=False) if ch_in != ch_out else nn.Identity()

    def forward(self, x):
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up_conv = nn.Conv2d(in_ch, out_ch * 4, 1, bias=False)
        self.shuffle = nn.PixelShuffle(2)
        if skip_ch:
            self.fuse = nn.Sequential(nn.Conv2d(out_ch + skip_ch, out_ch, 1, bias=False), nn.GroupNorm(gn_groups(out_ch), out_ch), nn.GELU())
        self.refine = PreActResBlock(out_ch)

    def forward(self, x, skip=None):
        x = self.shuffle(self.up_conv(x))
        if skip is not None:
            x = self.fuse(torch.cat([x, skip], dim=1))
        return self.refine(x)


class HoverHead(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = PreActResBlock(in_ch)
        self.head = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.head(self.block(x))


def decoder_path(enc_ch, c):
    return nn.ModuleDict({
        "bottleneck": PreActResBlock(enc_ch, c),
        "up3": UpBlock(c, c, c),
        "up2": UpBlock(c, c, c),
        "up1": UpBlock(c, c, c),
        "up_hr1": UpBlock(c, 0, c),
        "up_hr2": UpBlock(c, 0, c // 2),
        "refine": PreActResBlock(c // 2),
    })


def run_path(path, s3, p0, p1, p2):
    d = path["bottleneck"](s3)
    d = path["up3"](d, skip=p2)
    d = path["up2"](d, skip=p1)
    d = path["up1"](d, skip=p0)
    d = path["up_hr2"](path["up_hr1"](d))
    return path["refine"](d)


def xentropy(input, target):
    input = input.permute(0, 2, 3, 1)
    target = target.permute(0, 2, 3, 1)
    pred = torch.clamp(input / torch.sum(input, -1, keepdim=True), 10e-8, 1.0 - 10e-8)
    return (-torch.sum((target * torch.log(pred)), -1, keepdim=True)).mean()


def dice(input, target):
    input = input.permute(0, 2, 3, 1)
    target = target.permute(0, 2, 3, 1)
    inse = torch.sum(input * target, (0, 1, 2))
    l = torch.sum(input, (0, 1, 2))
    r = torch.sum(target, (0, 1, 2))
    return torch.sum(1.0 - (2.0 * inse + 1e-3) / (l + r + 1e-3))


def focal_tversky(input, target):
    input = torch.softmax(input.permute(0, 2, 3, 1), dim=-1)
    target = target.permute(0, 2, 3, 1)
    input = torch.flatten(torch.permute(input, (3, 1, 2, 0)), start_dim=1)
    target = torch.flatten(torch.permute(target, (3, 1, 2, 0)), start_dim=1)
    tp = torch.sum(input * target, 1)
    fp = torch.sum((1 - target) * input, 1)
    fn = torch.sum(target * (1 - input), 1)
    return torch.sum((1 - (tp + 1e-6) / (tp + 0.7 * fn + 0.3 * fp + 1e-6)) ** (4 / 3))

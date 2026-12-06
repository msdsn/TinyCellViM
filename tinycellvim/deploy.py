import copy
import re

import torch
import torch.nn as nn


def p94(c):
    return c + c // 47


def p47(c):
    return c


SPACE = {94: (96, p94), 47: (48, p47)}


def ident(n):
    return n, (lambda c: c)


def space(kind, n):
    if kind == "enc":
        return ident(n)
    if kind == "c":
        return SPACE[n]
    if kind == "cat":
        P, f = SPACE[n // 2]
        return 2 * P, (lambda c: f(c) if c < n // 2 else P + f(c - n // 2))
    if kind == "ps":
        P, f = SPACE[n // 4]
        return 4 * P, (lambda c: 4 * f(c // 4) + c % 4)
    raise ValueError(kind)


def pad_conv(conv, kin, kout):
    nin, fin = space(kin[0], kin[1])
    nout, fout = space(kout[0], kout[1])
    new = nn.Conv2d(nin, nout, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None).to(conv.weight.device)
    with torch.no_grad():
        new.weight.zero_()
        oi = torch.tensor([fout(c) for c in range(conv.out_channels)])
        ii = torch.tensor([fin(c) for c in range(conv.in_channels)])
        new.weight[oi[:, None], ii[None, :]] = conv.weight
        if conv.bias is not None:
            new.bias.zero_()
            new.bias[oi] = conv.bias
    return new


class MaskedGN(nn.Module):
    def __init__(self, gn, P, f):
        super().__init__()
        self.G, self.C, self.eps = gn.num_groups, P, gn.eps
        self.slot = P // gn.num_groups
        self.real = gn.num_channels // gn.num_groups
        w, b = torch.zeros(P), torch.zeros(P)
        idx = torch.tensor([f(c) for c in range(gn.num_channels)])
        w[idx], b[idx] = gn.weight.detach().float().cpu(), gn.bias.detach().float().cpu()
        self.register_buffer("w", w.view(1, P, 1, 1))
        self.register_buffer("b", b.view(1, P, 1, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = x.permute(0, 2, 3, 1).float().reshape(B, H * W, self.G, self.slot)
        n = self.real * H * W
        s1 = xf.sum(-1).sum(1)
        s2 = (xf * xf).sum(-1).sum(1)
        mean = (s1 / n)[:, None, :, None]
        var = (s2 / n)[:, None, :, None] - mean * mean
        y = (xf - mean) * torch.rsqrt(var.clamp_min(0) + self.eps)
        y = y.reshape(B, H, W, C) * self.w.view(1, 1, 1, C) + self.b.view(1, 1, 1, C)
        return y.permute(0, 3, 1, 2).to(x.dtype)


def kinds(name, conv):
    ci, co = conv.in_channels, conv.out_channels
    if name.startswith("skip_projs."):
        return ("enc", ci), ("c", co)
    if name.startswith("link_"):
        return ("c", ci), ("c", co)
    if re.search(r"_head\.head$", name):
        return ("c", ci), ("enc", co)
    if name.endswith(".up_conv"):
        return ("c", ci), ("ps", co)
    if name.endswith(".fuse.0"):
        return ("cat", ci), ("c", co)
    if re.search(r"bottleneck\.(conv1|skip)$", name):
        return ("enc", ci), ("c", co)
    return ("c", ci), ("c", co)


def aligned(model):
    m = copy.deepcopy(model)
    dec = m.decoder
    for name, mod in list(dec.named_modules()):
        if not name:
            continue
        parent = dec.get_submodule(name.rsplit(".", 1)[0]) if "." in name else dec
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(mod, nn.Conv2d):
            kin, kout = kinds(name, mod)
            setattr(parent, leaf, pad_conv(mod, kin, kout))
        elif isinstance(mod, nn.GroupNorm):
            n = mod.num_channels
            if "bottleneck.norm1" in name:
                continue
            P, f = SPACE[n]
            setattr(parent, leaf, MaskedGN(mod, P, f).to(next(model.parameters()).device))
    return m.eval()


@torch.no_grad()
def check(model, m, x):
    a, b = model(x), m(x)
    r = {k: float((a[k].float() - b[k].float()).abs().max()) for k in a}
    r["type_agree"] = float((a["nc"].argmax(1) == b["nc"].argmax(1)).float().mean())
    return r

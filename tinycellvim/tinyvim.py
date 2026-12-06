import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_conv(m):
    if isinstance(m, nn.Conv2d):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class Conv2d_BN(nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, groups=1):
        super().__init__()
        self.add_module("c", nn.Conv2d(a, b, ks, stride, pad, 1, groups, bias=False))
        self.add_module("bn", nn.BatchNorm2d(b))


class RepDW(nn.Module):
    def __init__(self, ed):
        super().__init__()
        self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = nn.Conv2d(ed, ed, 1, 1, 0, groups=ed)
        self.bn = nn.BatchNorm2d(ed)
        self.apply(init_conv)

    def forward(self, x):
        return self.bn((self.conv(x) + self.conv1(x)) + x)


class RepDWAxis(nn.Module):
    def __init__(self, ed, horizontal):
        super().__init__()
        self.conv1 = nn.Conv2d(ed, ed, 1, 1, 0, groups=ed)
        if horizontal:
            self.conv = Conv2d_BN(ed, ed, (1, 7), 1, (0, 3), groups=ed)
        else:
            self.conv = Conv2d_BN(ed, ed, (7, 1), 1, (3, 0), groups=ed)
        self.bn = nn.BatchNorm2d(ed)
        self.apply(init_conv)

    def forward(self, x):
        return self.bn((self.conv(x) + self.conv1(x)) + x)


class RepInception(nn.Module):
    def __init__(self, dim):
        super().__init__()
        gc = dim // 2
        self.dwconv_h = RepDWAxis(gc, True)
        self.dwconv_w = RepDWAxis(gc, False)
        self.split = (dim - gc, gc)

    def forward(self, x):
        x_w, x_h = torch.split(x, self.split, dim=1)
        return torch.cat((self.dwconv_w(x_w), self.dwconv_h(x_h)), dim=1)


class CrossScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        B, C, H, W = x.shape
        ctx.shape = (B, C, H, W)
        xs = x.new_empty((B, 4, C, H * W))
        xs[:, 0] = x.flatten(2, 3)
        xs[:, 1] = x.transpose(dim0=2, dim1=3).flatten(2, 3)
        xs[:, 2:4] = torch.flip(xs[:, 0:2], dims=[-1])
        return xs

    @staticmethod
    def backward(ctx, ys):
        B, C, H, W = ctx.shape
        L = H * W
        ys = ys[:, 0:2] + ys[:, 2:4].flip(dims=[-1]).view(B, 2, -1, L)
        y = ys[:, 0] + ys[:, 1].view(B, -1, W, H).transpose(dim0=2, dim1=3).contiguous().view(B, -1, L)
        return y.view(B, -1, H, W)


class CrossMerge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ys):
        B, K, D, H, W = ys.shape
        ctx.shape = (H, W)
        ys = ys.view(B, K, D, -1)
        ys = ys[:, 0:2] + ys[:, 2:4].flip(dims=[-1]).view(B, 2, D, -1)
        return ys[:, 0] + ys[:, 1].view(B, -1, W, H).transpose(dim0=2, dim1=3).contiguous().view(B, D, -1)

    @staticmethod
    def backward(ctx, x):
        H, W = ctx.shape
        B, C, L = x.shape
        xs = x.new_empty((B, 4, C, L))
        xs[:, 0] = x
        xs[:, 1] = x.view(B, C, H, W).transpose(dim0=2, dim1=3).flatten(2, 3)
        xs[:, 2:4] = torch.flip(xs[:, 0:2], dims=[-1])
        return xs.view(B, 4, C, H, W)


def assoc_scan(a, b):
    L = a.shape[-2]
    step = 1
    while step < L:
        a_prev = F.pad(a[..., :-step, :], (0, 0, step, 0), value=1.0)
        b_prev = F.pad(b[..., :-step, :], (0, 0, step, 0), value=0.0)
        b = a * b_prev + b
        a = a * a_prev
        step *= 2
    return b


def selective_scan(u, delta, A, B, C, D, delta_bias):
    with torch.autocast(device_type=u.device.type, enabled=False):
        u = u.float()
        delta = F.softplus(delta.float() + delta_bias.float()[None, :, None])
        dim = u.shape[1]
        G = B.shape[1]
        B = B.float().repeat_interleave(dim // G, dim=1).transpose(-1, -2)
        C = C.float().repeat_interleave(dim // G, dim=1).transpose(-1, -2)
        dA = torch.exp(delta.unsqueeze(-1) * A.float()[None, :, None, :])
        dBu = (delta * u).unsqueeze(-1) * B
        y = (assoc_scan(dA, dBu) * C).sum(-1)
        return y + u * D.float()[None, :, None]


def cross_selective_scan(x, x_proj_weight, dt_projs_weight, dt_projs_bias, A_logs, Ds, out_norm):
    B, D, H, W = x.shape
    N = A_logs.shape[1]
    K, _, R = dt_projs_weight.shape
    L = H * W
    xs = CrossScan.apply(x)
    x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, x_proj_weight)
    dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
    dts = torch.einsum("b k r l, k d r -> b k d l", dts, dt_projs_weight)
    xs = xs.view(B, -1, L)
    dts = dts.contiguous().view(B, -1, L)
    As = -torch.exp(A_logs.to(torch.float))
    ys = selective_scan(xs, dts, As, Bs.contiguous(), Cs.contiguous(), Ds.to(torch.float),
                        dt_projs_bias.view(-1).to(torch.float)).view(B, K, -1, H, W)
    y = CrossMerge.apply(ys).transpose(dim0=1, dim1=2).contiguous()
    return out_norm(y).view(B, H, W, -1).to(x.dtype)


def dt_projection(dt_rank, d_inner):
    dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
    std = dt_rank ** -0.5
    nn.init.uniform_(dt_proj.weight, -std, std)
    dt = torch.exp(torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
    with torch.no_grad():
        dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
    return dt_proj


class SS2D(nn.Module):
    def __init__(self, d_model, index):
        super().__init__()
        d_state, K = 8, 4
        self.index = index
        d_inner = int(d_model * (0.25, 0.5, 0.5, 0.75)[index])
        self.local_conv = RepDW(d_model - d_inner)
        self.split = (d_inner, d_model - d_inner)
        dt_rank = math.ceil(d_model / 16)
        self.out_norm = nn.LayerNorm(d_inner)
        self.in_proj = Conv2d_BN(d_model, d_model, 1)
        self.act = nn.SiLU()
        self.conv2d = RepInception(d_model)
        x_proj = [nn.Linear(d_inner, dt_rank + d_state * 2, bias=False) for _ in range(K)]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in x_proj], dim=0))
        dt_projs = [dt_projection(dt_rank, d_inner) for _ in range(K)]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in dt_projs], dim=0))
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(K * d_inner, 1)
        self.A_logs = nn.Parameter(torch.log(A))
        self.Ds = nn.Parameter(torch.ones(K * d_inner))
        self.out_proj = Conv2d_BN(d_model, d_model, 1)

    def forward(self, x):
        x = self.act(self.conv2d(self.in_proj(x)))
        x_low, x_high = torch.split(x, self.split, dim=1)
        H, W = x.shape[-2:]
        x_high = self.local_conv(x_high)
        if self.index < 3:
            x0 = x_low
            x_low = F.avg_pool2d(x_low, 2 ** (3 - self.index))
            res = x0 - F.interpolate(x_low, (H, W), mode="nearest")
        x_low = cross_selective_scan(x_low, self.x_proj_weight, self.dt_projs_weight, self.dt_projs_bias,
                                     self.A_logs, self.Ds, self.out_norm).permute(0, 3, 1, 2)
        if self.index < 3:
            x_low = F.interpolate(x_low, scale_factor=2 ** (3 - self.index), mode="bilinear") + res
        return self.out_proj(torch.cat((x_low, x_high), dim=1))


class FFN(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = Conv2d_BN(dim, hidden, 1)
        self.fc2 = Conv2d_BN(hidden, dim, 1)
        self.act = nn.GELU()
        self.apply(init_conv)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LocalBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = RepDW(dim)
        self.mlp = FFN(dim, 4 * dim)
        self.layer_scale = nn.Parameter(torch.ones(dim).unsqueeze(-1).unsqueeze(-1))
        self.apply(init_conv)

    def forward(self, x):
        return x + self.layer_scale * self.mlp(self.dwconv(x))


class TViMBlock(nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.op = SS2D(dim, index)
        self.mlp = FFN(dim, 4 * dim)

    def forward(self, x):
        x = x + self.op(x)
        return x + self.mlp(x)


class Embedding(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.proj = Conv2d_BN(a, b, 3, 2, 1)

    def forward(self, x):
        return self.proj(x)


def stage(dim, index, n):
    return nn.Sequential(*[TViMBlock(dim, index) if i == n - 1 or (index == 2 and i == n // 2) else LocalBlock(dim)
                           for i in range(n)])


class TinyViM(nn.Module):
    def __init__(self, widths, depths):
        super().__init__()
        w = widths
        self.patch_embed = nn.Sequential(Conv2d_BN(3, w[0] // 2, 3, 2, 1), nn.GELU(), Conv2d_BN(w[0] // 2, w[0], 3, 2, 1), nn.GELU())
        network = []
        for i in range(4):
            network.append(stage(w[i], i, depths[i]))
            if i < 3:
                network.append(Embedding(w[i], w[i + 1]))
        self.network = nn.ModuleList(network)
        for i in range(4):
            self.add_module(f"norm{2 * i}", nn.BatchNorm2d(w[i]))
        self.apply(init_conv)

    def forward(self, x):
        x = self.patch_embed(x)
        outs = []
        for i, block in enumerate(self.network):
            x = block(x)
            if i % 2 == 0:
                outs.append(getattr(self, f"norm{i}")(x))
        return outs

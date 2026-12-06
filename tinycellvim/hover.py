import hashlib
import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from skimage.segmentation import watershed

from .metrics import nuclei, score_image, tissue_mean
from .nn import HoverHead, decoder_path, dice, focal_tversky, gn_groups, run_path, xentropy

WIDTH = 94
NT_TUNE = None
PATHS = ("np", "hv", "nc")
LINKS = {"none": (), "seg": ("np", "hv"), "full": PATHS}
RELEASED = (0.5, 0.4, 10)
FG = (0.3, 0.4, 0.5, 0.6, 0.7)
MARKER = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
MIN_SIZE = (0, 10, 20, 30, 40, 60)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _rng_fork():
    return torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else [])


class Decoder(nn.Module):
    def __init__(self, cfg, enc_channels):
        super().__init__()
        c = WIDTH
        assert cfg.links in LINKS, cfg.links
        self.skip_projs = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, c, 1, bias=False), nn.GroupNorm(gn_groups(c), c)) for ch in enc_channels])
        self.paths = nn.ModuleDict({k: decoder_path(enc_channels[3], c) for k in PATHS})
        self.tissue_classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(enc_channels[3], cfg.num_tissues))
        self.np_head = HoverHead(c // 2, 2)
        self.hv_head = HoverHead(c // 2, 2)
        self.nc_head = HoverHead(c // 2, cfg.num_types)
        self.link_to = LINKS[cfg.links]
        self.drop = set(cfg.link_drop or ())
        assert self.drop <= {f"{j}2{k}" for k in self.link_to for j in PATHS if j != k}, (cfg.links, self.drop)
        self.sg = set(cfg.link_sg or ())
        assert self.sg <= set(PATHS), self.sg
        if self.link_to:
            with _rng_fork():
                for name, ch in (("link_mid", c), ("link_out", c // 2)):
                    links = nn.ModuleDict({f"{j}2{k}": nn.Conv2d(ch, ch, 1) for k in PATHS for j in PATHS if j != k and k in self.link_to and f"{j}2{k}" not in self.drop})
                    for m in links.values():
                        nn.init.zeros_(m.weight)
                        nn.init.zeros_(m.bias)
                    setattr(self, name, links)

    def link(self, links, d):
        src = {j: (d[j].detach() if j in self.sg else d[j]) for j in PATHS}
        return {k: (d[k] + sum(links[f"{j}2{k}"](src[j]) for j in PATHS if f"{j}2{k}" in links)) if k in self.link_to else d[k] for k in PATHS}

    def forward(self, feats):
        s0, s1, s2, s3 = feats
        p0, p1, p2 = [m(f) for m, f in zip(self.skip_projs, (s0, s1, s2))]
        tis = self.tissue_classifier(s3)
        if self.link_to:
            a = {}
            for k in PATHS:
                path = self.paths[k]
                d = path["bottleneck"](s3)
                d = path["up3"](d, skip=p2)
                d = path["up2"](d, skip=p1)
                a[k] = path["up1"](d, skip=p0)
            a = self.link(self.link_mid, a)
            f = {k: self.paths[k]["refine"](self.paths[k]["up_hr2"](self.paths[k]["up_hr1"](a[k]))) for k in PATHS}
            f = self.link(self.link_out, f)
        else:
            f = {k: run_path(self.paths[k], s3, p0, p1, p2) for k in PATHS}
        return {"np": self.np_head(f["np"]), "hv": self.hv_head(f["hv"]), "nc": self.nc_head(f["nc"]), "tissue": tis}


def hv_maps(inst):
    B, H, W = inst.shape
    dev = inst.device
    inst = inst.long()
    base = (torch.arange(B, device=dev) * (int(inst.max()) + 1)).view(B, 1, 1)
    key = torch.where(inst > 0, inst + base, torch.zeros_like(inst))
    uniq, inv = torch.unique(key, return_inverse=True)
    n = uniq.numel()
    inv = inv.view(-1)
    ys = torch.arange(H, device=dev, dtype=torch.float32).view(1, H, 1).expand(B, H, W).reshape(-1)
    xs = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, W).expand(B, H, W).reshape(-1)
    cnt = torch.zeros(n, device=dev).index_add_(0, inv, torch.ones_like(xs))
    cx = torch.zeros(n, device=dev).index_add_(0, inv, xs) / cnt.clamp(min=1)
    cy = torch.zeros(n, device=dev).index_add_(0, inv, ys) / cnt.clamp(min=1)
    dx = xs + 1 - torch.floor(cx + 0.5)[inv]
    dy = ys + 1 - torch.floor(cy + 0.5)[inv]
    fg = key.view(-1) > 0
    big = torch.full((n,), 1e9, device=dev)

    def norm(d):
        mn = big.clone().scatter_reduce_(0, inv, torch.where(fg, d, big[inv]), "amin")[inv]
        mx = (-big).clone().scatter_reduce_(0, inv, torch.where(fg, d, -big[inv]), "amax")[inv]
        out = torch.where(d < 0, d / (-mn).clamp(min=1e-6), torch.zeros_like(d))
        out = torch.where(d > 0, d / mx.clamp(min=1e-6), out)
        return torch.where(fg, out, torch.zeros_like(d)).view(B, H, W)
    return torch.stack([norm(dx), norm(dy)], 1)


def focal_tversky_np(input, target):
    target = target.permute(0, 2, 3, 1).view(-1)
    input = torch.softmax(input.permute(0, 2, 3, 1), dim=-1).view(-1)
    tp = (input * target).sum()
    fp = ((1 - target) * input).sum()
    fn = (target * (1 - input)).sum()
    return (1 - (tp + 1e-6) / (tp + 0.7 * fn + 0.3 * fp + 1e-6)) ** (4 / 3)


def msge(input, target, focus):
    r = torch.arange(-2, 3, dtype=torch.float32, device=input.device)
    h, v = torch.meshgrid(r, r, indexing="ij")
    kh = (h / (h * h + v * v + 1.0e-15)).view(1, 1, 5, 5)
    kv = (v / (h * h + v * v + 1.0e-15)).view(1, 1, 5, 5)

    def grad(x):
        x = x.permute(0, 2, 3, 1)
        return torch.cat([F.conv2d(x[..., 0].unsqueeze(1), kh, padding=2), F.conv2d(x[..., 1].unsqueeze(1), kv, padding=2)], dim=1).permute(0, 2, 3, 1).contiguous()
    focus = focus.permute(0, 2, 3, 1)[..., 1][..., None].float()
    focus = torch.cat([focus, focus], dim=-1)
    d = grad(input) - grad(target)
    return (focus * (d * d)).sum() / (focus.sum() + 1.0e-8)


def loss(cfg, out, b):
    np_p = out["np"].float().softmax(1)
    nc_p = out["nc"].float().softmax(1)
    hv = out["hv"].float()
    np_t = F.one_hot((b["inst"] > 0).long(), 2).permute(0, 3, 1, 2).float()
    nc_t = F.one_hot(b["type"], cfg.num_types).permute(0, 3, 1, 2).float()
    l_np = focal_tversky_np(np_p, np_t) + dice(np_p, np_t)
    d = hv - b["hv"]
    l_hv = 2.5 * (d * d).mean() + 8.0 * msge(hv, b["hv"], np_t)
    l_nc = 0.5 * xentropy(nc_p, nc_t) + 0.2 * dice(nc_p, nc_t) + 0.5 * focal_tversky(nc_p, nc_t)
    l_ts = cfg.w_tissue * F.cross_entropy(out["tissue"].float(), b["tissue"])
    return l_np + l_hv + l_nc + l_ts, {"np": l_np.detach(), "hv": l_hv.detach(), "nc": l_nc.detach(), "ts": l_ts.detach()}


def export(out):
    lg = out["np"].float()
    return {"npd": (lg[:, 1] - lg[:, 0]).cpu().numpy(), "hv": out["hv"].float().cpu().numpy(),
            "type": out["nc"].argmax(1).to(torch.uint8).cpu().numpy(), "nc_fg": out["nc"][:, 1:].to(torch.float16).cpu().numpy()}


def logit(t):
    return math.log(t / (1.0 - t))


def drop_small(lab, min_size):
    lab[np.bincount(lab.ravel())[lab] < min_size] = 0
    return lab


def energy(hv):
    h = cv2.normalize(hv[0].astype(np.float32), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    v = cv2.normalize(hv[1].astype(np.float32), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sh = 1 - cv2.normalize(cv2.Sobel(h, cv2.CV_64F, 1, 0, ksize=21), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sv = 1 - cv2.normalize(cv2.Sobel(v, cv2.CV_64F, 0, 1, ksize=21), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    return np.maximum(sh, sv)


def foreground(npd, fg):
    return ndimage.label(np.array(npd > logit(fg), dtype=np.int32))[0]


def basins(e, lab, min_size):
    blb = drop_small(lab.copy(), min_size)
    blb[blb > 0] = 1
    overall = e - (1 - blb)
    overall[overall < 0] = 0
    return blb, overall, -cv2.GaussianBlur((1.0 - overall) * blb, (3, 3), 0)


def markers(overall, blb, marker, min_size):
    m = blb - np.array(overall >= marker, dtype=np.int32)
    m[m < 0] = 0
    m = cv2.morphologyEx(ndimage.binary_fill_holes(m).astype("uint8"), cv2.MORPH_OPEN, KERNEL)
    return drop_small(ndimage.label(m)[0], min_size)


def instances(npd, hv, fg, marker, min_size):
    blb, overall, dist = basins(energy(hv), foreground(npd, fg), min_size)
    return watershed(dist, markers=markers(overall, blb, marker, min_size), mask=blb).astype(np.int32)


def majority(inst, typ):
    ids, types, _ = nuclei(inst, typ)
    return {int(i): int(t) for i, t in zip(ids, types)}


def readout(o, post):
    inst = instances(o["npd"], o["hv"], *post)
    return inst, majority(inst, o["type"])


def cells(o, inst, types):
    n = int(inst.max())
    lab = inst.ravel()
    ys, xs = np.indices(inst.shape)
    area = np.bincount(lab, minlength=n + 1)[1:].astype(np.float64)
    a = np.maximum(area, 1)
    z = np.stack([np.bincount(lab, np.asarray(c, np.float64).ravel(), n + 1)[1:] for c in o["nc_fg"]], 1) / a[:, None]
    z = np.exp(z - z.max(1, keepdims=True))
    conf = np.bincount(lab, (1.0 / (1.0 + np.exp(-np.asarray(o["npd"], np.float64)))).ravel(), n + 1)[1:] / a
    return np.column_stack([np.bincount(lab, xs.ravel(), n + 1)[1:] / a, np.bincount(lab, ys.ravel(), n + 1)[1:] / a,
                            [types.get(i, 0) for i in range(1, n + 1)], area, conf, z / z.sum(1, keepdims=True)])


def grid_image(o, gi, gt):
    e = energy(o["hv"])
    rows = np.empty((len(FG), len(MARKER), len(MIN_SIZE), 2))
    seen = {}
    for a, fg in enumerate(FG):
        lab = foreground(o["npd"], fg)
        for c, ms in enumerate(MIN_SIZE):
            blb, overall, dist = basins(e, lab, ms)
            for b, mk in enumerate(MARKER):
                m = markers(overall, blb, mk, ms)
                key = hashlib.blake2b(blb.tobytes() + m.tobytes(), digest_size=16).digest()
                if key not in seen:
                    inst = watershed(dist, markers=m, mask=blb).astype(np.int32)
                    r = score_image(gi, gt, inst, majority(inst, o["type"]), **({"nt": NT_TUNE} if NT_TUNE else {}))
                    seen[key] = r["bpq"], r["mpq"]
                rows[a, b, c] = seen[key]
    return rows


def tune(rows, tissue):
    tab = np.array([[[[tissue_mean(rows[:, a, b, c, k], tissue) for k in (0, 1)] for c in range(len(MIN_SIZE))]
                     for b in range(len(MARKER))] for a in range(len(FG))])
    obj = tab[..., 0] + tab[..., 1]

    def key(i):
        fg, mk, ms = FG[i[0]], MARKER[i[1]], MIN_SIZE[i[2]]
        return (obj[i] if np.isfinite(obj[i]) else -np.inf, -round(abs(fg - RELEASED[0]), 9), -round(abs(mk - RELEASED[1]), 9),
                -abs(ms - RELEASED[2]), -fg, -mk, -ms)
    a, b, c = max(np.ndindex(obj.shape), key=key)
    return (FG[a], MARKER[b], MIN_SIZE[c]), tab

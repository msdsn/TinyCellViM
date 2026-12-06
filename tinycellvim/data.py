import csv
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

TISSUES = ["Adrenal_gland", "Bile-duct", "Bladder", "Breast", "Cervix", "Colon", "Esophagus", "HeadNeck", "Kidney", "Liver",
           "Lung", "Ovarian", "Pancreatic", "Prostate", "Skin", "Stomach", "Testis", "Thyroid", "Uterus"]
SPLITS = {1: (0, 1, 2), 2: (1, 0, 2), 3: (2, 1, 0)}
DISK = 10.5


def prepare(src, dst):
    for fold in range(3):
        d = os.path.join(src, f"fold{fold}")
        names = sorted(n for n in os.listdir(os.path.join(d, "images")) if n.endswith(".png"))
        with open(os.path.join(d, "types.csv")) as f:
            tissue = {row["img"]: row["type"] for row in csv.DictReader(f)}
        N = len(names)
        arrays = {"img": np.zeros((N, 256, 256, 3), np.uint8), "inst": np.zeros((N, 256, 256), np.int32),
                  "type": np.zeros((N, 256, 256), np.uint8), "tissue": np.zeros(N, np.int64)}
        for j, name in enumerate(names):
            arrays["img"][j] = cv2.cvtColor(cv2.imread(os.path.join(d, "images", name), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            lab = np.load(os.path.join(d, "labels", name[:-4] + ".npy"), allow_pickle=True).item()
            arrays["inst"][j] = lab["inst_map"]
            arrays["type"][j] = lab["type_map"]
            arrays["tissue"][j] = TISSUES.index(tissue[name])
        out = os.path.join(dst, f"fold{fold}")
        os.makedirs(out, exist_ok=True)
        for k, v in arrays.items():
            np.save(os.path.join(out, f"{k}.npy"), v)
        with open(os.path.join(out, "names.txt"), "w") as f:
            f.write("\n".join(names))


class Files:
    def __init__(self, d, n):
        self.d, self.n = d, n

    def __len__(self):
        return self.n

    def __getitem__(self, j):
        return np.load(os.path.join(self.d, f"{j}.npy"), mmap_mode="r")


def load_fold(root, fold):
    d = os.path.join(root, f"fold{fold}" if isinstance(fold, int) else fold)
    with open(os.path.join(d, "names.txt")) as f:
        names = f.read().splitlines()
    out = {}
    for k in sorted(os.listdir(d)):
        if k.startswith("."):
            continue
        p = os.path.join(d, k)
        if k.endswith(".npy"):
            out[k[:-4]] = np.load(p, mmap_mode="r")
        elif os.path.isdir(p):
            out[k] = Files(p, len(names))
    out.setdefault("tissue", np.zeros(len(names), np.int64))
    out["names"] = names
    return out


def windows(n, tile, stride):
    starts = list(range(0, max(n - tile, 0) + 1, stride))
    if starts[-1] < n - tile:
        starts.append(n - tile)
    ends = [s + tile - (tile - stride) // 2 for s in starts[:-1]] + [n]
    return list(zip(starts, [0] + ends[:-1], ends))


def train_set(root, parts, tile, stride):
    folds = [load_fold(root, p) for p in (parts if isinstance(parts, list) else [parts])]
    if len(folds) == 1 and isinstance(folds[0]["img"], np.ndarray) and folds[0]["img"].shape[1:3] == (tile, tile):
        return folds[0]
    tiles = []
    for f, fold in enumerate(folds):
        for j in range(len(fold["img"])):
            H, W = fold["img"][j].shape[:2]
            tiles += [(f, j, y, x) for y, _, _ in windows(H, tile, stride) for x, _, _ in windows(W, tile, stride)]
    return {"folds": folds, "tiles": np.array(tiles, np.int64), "tile": tile}


def size(fold):
    return len(fold["tiles"]) if "tiles" in fold else len(fold["img"])


def disks(pts, y0, x0, h, w, r):
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    p = p[(p[:, 2] > 0) & (p[:, 0] > x0 - r - 1) & (p[:, 0] < x0 + w + r) & (p[:, 1] > y0 - r - 1) & (p[:, 1] < y0 + h + r)]
    inst, typ, best = np.zeros((h, w), np.int32), np.zeros((h, w), np.uint8), np.full((h, w), np.inf)
    for k, (x, y, c) in enumerate(p, 1):
        ya, yb = max(int(np.ceil(y - r)) - y0, 0), min(int(np.floor(y + r)) + 1 - y0, h)
        xa, xb = max(int(np.ceil(x - r)) - x0, 0), min(int(np.floor(x + r)) + 1 - x0, w)
        if ya >= yb or xa >= xb:
            continue
        d = (np.arange(ya, yb)[:, None] + y0 - y) ** 2 + (np.arange(xa, xb)[None] + x0 - x) ** 2
        m = (d <= r * r) & (d < best[ya:yb, xa:xb])
        best[ya:yb, xa:xb][m], inst[ya:yb, xa:xb][m], typ[ya:yb, xa:xb][m] = d[m], k, c
    return inst, typ


def labels(g, j, y, x, T):
    if "pts" in g:
        H, W = g["img"][j].shape[:2]
        return disks(g["pts"][j], y, x, min(T, H - y), min(T, W - x), DISK)
    return g["inst"][j][y:y + T, x:x + T], g["type"][j][y:y + T, x:x + T]


def samples(fold):
    if "tiles" not in fold:
        for i in range(len(fold["img"])):
            yield fold["inst"][i], fold["type"][i], fold["tissue"][i]
        return
    T = fold["tile"]
    for f, j, y, x in fold["tiles"]:
        g = fold["folds"][f]
        yield (*labels(g, j, y, x, T), g["tissue"][j])


def relabel(x):
    seen = np.bincount(x.ravel()) > 0
    seen[0] = False
    return (np.cumsum(seen) * seen)[x].astype(np.int32)


def crop(fold, idx):
    T, dev = fold["tile"], fold["dev"]
    rows = [(fold["folds"][f], j, y, x) for f, j, y, x in fold["tiles"][idx]]
    labs = [labels(g, j, y, x, T) for g, j, y, x in rows]
    return {"img": torch.from_numpy(np.stack([np.asarray(g["img"][j][y:y + T, x:x + T]) for g, j, y, x in rows])).permute(0, 3, 1, 2).contiguous().to(dev),
            "inst": torch.from_numpy(np.stack([relabel(np.asarray(i, np.int64)) for i, _ in labs])).to(dev),
            "type": torch.from_numpy(np.stack([np.asarray(t) for _, t in labs]).astype(np.uint8)).to(dev),
            "tissue": torch.tensor([int(g["tissue"][j]) for g, j, _, _ in rows], device=dev)}


def to_device(fold, dev, chunk=4096):
    if "tiles" in fold:
        return {**fold, "dev": dev}
    out = {}
    for k in ("img", "inst", "type", "tissue"):
        a = fold[k]
        dt = np.dtype(np.int32) if a.dtype == np.uint16 else a.dtype
        shape = (a.shape[0], a.shape[3], a.shape[1], a.shape[2]) if k == "img" else a.shape
        t = torch.empty(shape, dtype=torch.from_numpy(np.zeros(0, dt)).dtype, device=dev)
        for s in range(0, len(a), chunk):
            c = torch.from_numpy(np.array(a[s:s + chunk], dtype=dt)).to(dev)
            t[s:s + chunk] = c.permute(0, 3, 1, 2) if k == "img" else c
        out[k] = t
    return out


def d4(x, k):
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return x.flip(-1) if k >= 4 else x


def d4_batch(x, ks):
    out = torch.empty_like(x)
    for k in set(ks):
        idx = [i for i, kk in enumerate(ks) if kk == k]
        out[idx] = d4(x[idx], k)
    return out


def gauss_blur(x, sigma):
    r = 4
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t[None] ** 2) / (2 * sigma[:, None] ** 2))
    k = k / k.sum(1, keepdim=True)
    B, C, H, W = x.shape
    xp = F.pad(x, (r, r, r, r), mode="reflect").reshape(1, B * C, H + 2 * r, W + 2 * r)
    y = F.conv2d(xp, k.repeat_interleave(C, 0).view(B * C, 1, 1, 2 * r + 1), groups=B * C)
    y = F.conv2d(y, k.repeat_interleave(C, 0).view(B * C, 1, 2 * r + 1, 1), groups=B * C)
    return y.view(B, C, H, W)


def photometric(x, gen):
    B = x.shape[0]
    dev = x.device

    def u(lo, hi):
        return torch.rand(B, generator=gen, device=dev) * (hi - lo) + lo

    def on(p):
        return (torch.rand(B, generator=gen, device=dev) < p).view(B, 1, 1, 1)

    m = on(0.2)
    b = u(0.75, 1.25).view(B, 1, 1, 1)
    c = u(0.75, 1.25).view(B, 1, 1, 1)
    s = u(0.9, 1.1).view(B, 1, 1, 1)
    y = x * b
    mean = y.mean(dim=(1, 2, 3), keepdim=True)
    y = (y - mean) * c + mean
    gray = 0.299 * y[:, :1] + 0.587 * y[:, 1:2] + 0.114 * y[:, 2:3]
    y = (y - gray) * s + gray
    x = torch.where(m, y.clamp(0, 1), x)
    m = on(0.2)
    if m.any():
        x = torch.where(m, gauss_blur(x, u(0.3, 1.6)), x)
    m = on(0.15)
    if m.any():
        y = F.interpolate(F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.where(m, y, x)
    m = on(0.25)
    std = (u(10, 50).sqrt() / 255.0).view(B, 1, 1, 1)
    noise = torch.randn(x.shape, generator=gen, device=dev) * std
    return torch.where(m, (x + noise).clamp(0, 1), x)


def normalize(x):
    return (x - 0.5) / 0.5


def inputs(img, dev):
    return normalize(torch.from_numpy(np.ascontiguousarray(img)).to(dev).permute(0, 3, 1, 2).float() / 255.0)


def cell_tissue_weights(fold, gamma, mode="cell+tissue", nt=6):
    tissue, present, ncls = [], [], np.zeros(nt - 1)
    for inst, typ, t in samples(fold):
        inst = np.asarray(inst, np.int64).ravel()
        counts = np.bincount(inst * nt + np.asarray(typ).ravel(), minlength=(inst.max() + 1) * nt).reshape(-1, nt)[1:, 1:]
        cls = counts[counts.sum(1) > 0].argmax(1)
        row = np.zeros(nt - 1)
        row[cls] = 1
        present.append(row)
        tissue.append(t)
        ncls += np.bincount(cls, minlength=nt - 1)
    tissue, present = np.array(tissue, np.int64), np.array(present).reshape(-1, nt - 1)
    tc = np.bincount(tissue).astype(np.float64)
    k = tc.sum()
    tw = k / (gamma * tc[tissue] + (1 - gamma) * k)
    ncls = np.clip(ncls, 1, None)
    kc = ncls.sum()
    wv = kc / (gamma * ncls + (1 - gamma) * kc)
    cw = (1 - gamma) * present.max(-1) + gamma * (present * wv).sum(-1)
    if mode == "points":
        ann = present.any(1)
        return 0.5 * np.where(ann, cw, 0) / cw[ann].sum() + 0.5 / len(cw)
    cw[cw == 0] = cw[cw > 0].min()
    w = cw / cw.max()
    if mode == "cell+tissue":
        w = tw / tw.max() + w
    return w / w.sum()


def warp(x, inst, typ, theta):
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    lab = torch.stack([inst, typ], 1).float()
    lab = F.grid_sample(lab, grid, mode="nearest", padding_mode="reflection", align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False), lab[:, 0].round().long(), lab[:, 1].round().long()


def cellvit_geometry(x, inst, typ, gen):
    B, _, H, W = x.shape
    dev = x.device

    def on(p):
        return (torch.rand(B, generator=gen, device=dev) < p).tolist()
    theta = torch.eye(2, 3, device=dev).repeat(B, 1, 1)
    for i, (c, e) in enumerate(zip(on(0.1), on(0.2))):
        if c:
            s = float(torch.rand(1, generator=gen, device=dev)) * 0.5 + 0.5
            t = (torch.rand(2, generator=gen, device=dev) * 2 - 1) * (1 - s)
            theta[i] = torch.tensor([[s, 0, float(t[0])], [0, s, float(t[1])]], device=dev)
        if e:
            src = torch.tensor([[-1 / 3, -1 / 3], [1 / 3, -1 / 3], [-1 / 3, 1 / 3]], device=dev)
            dst = src + (torch.rand(3, 2, generator=gen, device=dev) * 2 - 1) * (2 * 15 / torch.tensor([W, H], device=dev))
            a = torch.linalg.solve(torch.cat([dst, torch.ones(3, 1, device=dev)], 1), torch.cat([src, torch.ones(3, 1, device=dev)], 1))[:, :2].T
            theta[i] = a @ torch.cat([theta[i], torch.tensor([[0, 0, 1.0]], device=dev)])
    moved = [i for i in range(B) if not torch.equal(theta[i], torch.eye(2, 3, device=dev))]
    if moved:
        m = torch.tensor(moved, device=dev)
        x[m], inst[m], typ[m] = warp(x[m], inst[m], typ[m], theta[m])
    return x, inst, typ


def cellvit_color(x, gen):
    from skimage.segmentation import slic
    B, _, H, W = x.shape
    dev = x.device

    def on(p):
        return (torch.rand(B, generator=gen, device=dev) < p).view(B, 1, 1, 1)
    yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
    ang = (torch.rand(B, generator=gen, device=dev) * 2 - 1) * 0.05 * 2 * np.pi
    c, s = torch.cos(ang), torch.sin(ang)
    rot = torch.zeros(B, 3, 3, device=dev)
    rot[:, 0, 0], rot[:, 1, 1], rot[:, 1, 2], rot[:, 2, 1], rot[:, 2, 2] = 1, c, -s, s, c
    m = torch.linalg.inv(yiq) @ rot @ yiq
    y = torch.einsum("bij,bjhw->bihw", m, x).clamp(0, 1)
    x = torch.where(on(0.2), y, x)
    for i in torch.nonzero(on(0.1).view(-1)).view(-1).tolist():
        img = x[i].permute(1, 2, 0).cpu().numpy()
        seg = slic(img, n_segments=100, start_label=0)
        rep = np.random.default_rng(int(torch.randint(0, 2 ** 31, (1,), generator=gen, device=dev))).random(seg.max() + 1) < 0.1
        if rep.any():
            mean = np.stack([np.bincount(seg.ravel(), img[..., k].ravel(), seg.max() + 1) / np.bincount(seg.ravel(), minlength=seg.max() + 1) for k in range(3)], -1)
            img = np.where(rep[seg][..., None], mean[seg], img)
            x[i] = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1).to(dev)
    zoom = on(0.1).view(-1)
    if zoom.any():
        z = x[zoom]
        acc = z.clone()
        for f in (1.01, 1.02, 1.03, 1.04):
            big = F.interpolate(z, scale_factor=f, mode="bilinear", align_corners=False)
            dy, dx = (big.shape[-2] - H) // 2, (big.shape[-1] - W) // 2
            acc += big[..., dy:dy + H, dx:dx + W]
        x[zoom] = acc / 5
    return x


def train_batch(fold, gen, tgen, bs, p, aug="standard"):
    n = size(fold)
    idx = gen.integers(0, n, bs) if p is None else gen.choice(n, bs, p=p)
    if "tiles" in fold:
        b = crop(fold, idx)
    else:
        idx = torch.from_numpy(idx).to(fold["img"].device)
        b = {k: fold[k][idx] for k in ("img", "inst", "type", "tissue")}
    ks = gen.integers(0, 8, bs).tolist()
    x, inst, typ = d4_batch(b["img"], ks).float() / 255.0, d4_batch(b["inst"], ks).long(), d4_batch(b["type"], ks).long()
    if aug == "cellvit":
        x, inst, typ = cellvit_geometry(x, inst, typ, tgen)
        x = cellvit_color(photometric(x, tgen), tgen)
    else:
        x = photometric(x, tgen)
    return normalize(x), {"inst": inst, "type": typ, "tissue": b["tissue"], "d4": torch.tensor(ks)}

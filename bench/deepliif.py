import argparse
import os

import cv2
import numpy as np
from scipy import ndimage

from bench.common import write
from tinycellvim import metrics

PARTS = {"deepliif_train": "DeepLIIF_Training_Set", "deepliif_val": "DeepLIIF_Validation_Set", "deepliif_test": "DeepLIIF_Testing_Set"}
KEYS = ("IoU", "P", "R", "F1", "Dice", "PixAcc")
SHOW = ("Dice", "Dice_pos", "Dice_neg", "IoU", "bPQ")
CLASSES = ("Positive", "Negative")


def instances(seg):
    edge = seg[..., 1] > 0
    pos, neg = (seg[..., 0] > 0) & ~edge, (seg[..., 2] > 0) & ~edge
    inst, n = ndimage.label(pos | neg)
    lut = np.where(np.bincount(inst.ravel(), pos.ravel(), n + 1) >= np.bincount(inst.ravel(), neg.ravel(), n + 1), 1, 2).astype(np.uint8)
    lut[0] = 0
    return inst.astype(np.int32), lut[inst]


def touching(inst):
    p, (H, W) = np.pad(inst, 1), inst.shape
    edge = np.zeros(inst.shape, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            n = p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
            edge |= (inst > 0) & (n > 0) & (n != inst)
    return edge


def render(inst, types):
    lut = np.zeros(max(int(inst.max()), max(types, default=0)) + 1, np.uint8)
    for k, c in types.items():
        lut[k] = c
    t, edge = lut[inst], touching(inst)
    return (255 * np.stack([(t == 1) & ~edge, edge, (t == 2) & ~edge], -1)).astype(np.uint8)


def masks(rgb, thresh=100, boundary=100, small=50):
    r, g, b = (rgb[..., k].astype(np.int16) for k in range(3))
    edge = g >= boundary
    pos = (r > thresh) & ~edge & (b <= r)
    neg = (b > thresh) & ~edge & (r < b)
    lab, n = ndimage.label(pos | neg, np.ones((3, 3), bool))
    keep = np.bincount(lab.ravel(), minlength=n + 1) >= small
    keep[0] = False
    red = keep & (np.bincount(lab.ravel(), pos.ravel(), n + 1) >= np.bincount(lab.ravel(), neg.ravel(), n + 1))
    return red[lab], (keep & ~red)[lab]


def stats(m, g):
    tp, fp, fn = int((m & g).sum()), int((m & ~g).sum()), int((~m & g).sum())
    if tp == 0:
        return (0.0 if g.any() or fp > 0 else 1.0,) * 6
    p, r = tp / (tp + fp), tp / (tp + fn)
    return tp / (tp + fp + fn), p, r, 2 * p * r / (p + r), 2 * tp / (2 * tp + fp + fn), (m.size - fp - fn) / m.size


def compare(pos, neg, seg):
    return {f"{k}_{s}": v for s, m, g in (("pos", pos, seg[..., 0] > 0), ("neg", neg, seg[..., 2] > 0)) for k, v in zip(KEYS, stats(m, g))}


def score(gt, pred):
    row = compare(*masks(render(pred["inst"], pred["types"])), np.asarray(gt["seg"]))
    r = metrics.score_image(np.asarray(gt["inst"]).astype(np.int32), np.asarray(gt["type"]), pred["inst"], pred["types"], len(CLASSES) + 1)
    return {**row, "bpq": r["bpq"], "mpq": r["mpq"], "det": r["det"], "dice_bin": r["dice"]}


def aggregate(rows, fold, prior):
    out = {}
    for k in KEYS:
        pos, neg = (100 * np.array([r[f"{k}_{s}"] for r in rows]) for s in ("pos", "neg"))
        out.update({k: float(np.mean((pos + neg) / 2)), f"{k}_pos": float(pos.mean()), f"{k}_neg": float(neg.mean())})
    out["per_image_Dice"] = [50 * (r["Dice_pos"] + r["Dice_neg"]) for r in rows]
    inst = metrics.summarize([{"bpq": r["bpq"], "mpq": r["mpq"], "det": r["det"], "dice": r["dice_bin"]} for r in rows],
                             np.zeros(len(rows), np.int64), CLASSES)
    out.update({"bPQ": inst["bPQ_image_mean"], "mPQ": inst["mPQ_image_mean"], "F1": inst["F1"],
                "Dice_binary": inst["Dice"], **{k: v for k, v in inst.items() if k.startswith("F1_")}})
    return out


def prepare(src, dst):
    dirs = {os.path.basename(r): r for r, _, _ in os.walk(src) if "__MACOSX" not in r}
    for part, folder in PARTS.items():
        names = sorted(n for n in os.listdir(dirs[folder]) if n.endswith(".png") and not n.startswith("."))
        arrays = {"img": [], "inst": [], "type": [], "seg": []}
        for n in names:
            im = cv2.cvtColor(cv2.imread(os.path.join(dirs[folder], n)), cv2.COLOR_BGR2RGB)
            h = im.shape[0]
            assert im.shape[1] % h == 0, n
            inst, typ = instances(im[:, -h:])
            for k, v in zip(arrays, (im[:, :h], inst, typ, im[:, -h:])):
                arrays[k].append(np.ascontiguousarray(v))
        write(os.path.join(dst, part), names, arrays)
        print(f"{part}: {len(names)} images, {sum(int(i.max()) for i in arrays['inst'])} nuclei", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    prepare(a.src, a.dst)

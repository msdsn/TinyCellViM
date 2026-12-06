import argparse
import csv
import os

import cv2
import numpy as np

from bench.common import match, write

CLASSES = {"Diverse": 0, "Tumor cell": 1, "CD3+ immune cell": 2, "Other cell": 3}
SHORT = ("tumour", "cd3", "other")
INDICATIONS = ("HNSCC", "NSCLC", "TNBC", "GC")
PARTS = {"cd3_train": [("HNSCC", range(1, 23), "")], "cd3_val": [("HNSCC", range(23, 28), "")],
         "cd3_test": [("HNSCC", range(28, 33), "_consensus")] + [(i, range(16, 21), "_consensus") for i in INDICATIONS[1:]]}
RADIUS = 25
STEPS = np.arange(11) / 10
PATCH = 256
SHOW = ("AP", "AP_all_tumour", "AP_all_cd3", "AP_all_other")


def boxes(path):
    with open(path) as f:
        rows = [((float(r["XMin"]) + float(r["XMax"])) / 2, (float(r["YMin"]) + float(r["YMax"])) / 2, CLASSES[r["Cell Type"]]) for r in csv.DictReader(f)]
    return np.array(rows, np.float64).reshape(-1, 3)


def counts(g, d):
    out = np.zeros((len(STEPS), 3, len(SHORT) + 1), np.int64)
    for s, t in enumerate(STEPS):
        e = d[d[:, 3] >= t]
        i, j = match(g[:, :2], e[:, :2], RADIUS)
        gc, dc = g[i, 2].astype(np.int64), e[j, 2].astype(np.int64)
        real, ok = gc > 0, gc == dc
        np.add.at(out[s, 0], gc[real & ok], 1)
        np.add.at(out[s, 1], dc[real & ~ok], 1)
        np.add.at(out[s, 2], gc[real & ~ok], 1)
        np.add.at(out[s, 1], np.delete(e[:, 2], j).astype(np.int64), 1)
        np.add.at(out[s, 2], np.delete(g[:, 2], i).astype(np.int64), 1)
    return out[..., 1:]


def ap(c):
    tp, fp, fn = c[::-1, 0], c[::-1, 1], c[::-1, 2]
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    r = tp / np.maximum(tp + fn, 1)
    return (np.maximum(r[1:] - r[:-1], 0) * p[:-1]).sum(0)


def score(gt, pred):
    c = pred["cells"]
    d = c[c[:, 2] > 0][:, [0, 1, 2, 4]]
    d[:, 3] = np.minimum(d[:, 3], 0.999)
    return counts(np.asarray(gt["pts"], np.float64).reshape(-1, 3), d)


def aggregate(rows, fold, prior):
    t, out = np.asarray(fold["tissue"]), {}
    for k, name in [(-1, "all")] + list(enumerate(INDICATIONS)):
        sel = [r for r, ti in zip(rows, t) if k < 0 or ti == k]
        if sel:
            a = ap(np.sum(sel, 0))
            out.update({f"AP_{name}_{c}": float(v) for c, v in zip(SHORT, a)})
            out[f"AP_{name}"] = float(a.mean())
    out["AP"] = out["AP_all"]
    return out


def prepare(src, dst):
    for part, groups in PARTS.items():
        names = [f"{ind}_{k:02d}" for ind, ks, _ in groups for k in ks]
        csvs = [f"{ind}_{k:02d}{suffix}.csv" for ind, ks, suffix in groups for k in ks]
        img = [cv2.cvtColor(cv2.imread(os.path.join(src, n + ".tif")), cv2.COLOR_BGR2RGB) for n in names]
        pts = [boxes(os.path.join(src, c)) for c in csvs]
        tissue = [INDICATIONS.index(n.split("_")[0]) for n in names]
        if part == "cd3_test":
            cut = [(f"{n}_{y}_{x}", im[y:y + PATCH, x:x + PATCH], p[(p[:, 0] >= x) & (p[:, 0] < x + PATCH) & (p[:, 1] >= y) & (p[:, 1] < y + PATCH)] - [x, y, 0], t)
                   for n, im, p, t in zip(names, img, pts, tissue)
                   for y in range(0, im.shape[0] - PATCH + 1, PATCH) for x in range(0, im.shape[1] - PATCH + 1, PATCH)]
            names, img, pts, tissue = (list(v) for v in zip(*cut))
        arrays = {"img": np.stack(img) if part == "cd3_test" else img, "pts": pts, "tissue": np.array(tissue, np.int64)}
        write(os.path.join(dst, part), names, arrays)
        print(f"{part}: {len(names)} images, {sum(len(p) for p in pts)} cells", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("src")
    cli.add_argument("dst")
    a = cli.parse_args()
    prepare(a.src, a.dst)

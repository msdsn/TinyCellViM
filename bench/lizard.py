import argparse
import csv
import glob
import os

import numpy as np

from bench.common import lut_of, pq, write
from tinycellvim import metrics

CLASSES = ("Neutrophil", "Epithelial", "Lymphocyte", "Plasma", "Eosinophil", "Connective")
NC = len(CLASSES) + 1
SHOW = ("bPQ", "mPQ+")


def score(gt, pred):
    gi, gc = np.asarray(gt["inst"]).astype(np.int32), np.asarray(gt["gt_type"] if "gt_type" in gt else gt["type"])
    pi, pc = pred["inst"], lut_of(pred)[pred["inst"]]
    g = metrics.remap_label(gi)
    stats = [pq(metrics.remap_label(np.where(gc == c, gi, 0)), metrics.remap_label(np.where(pc == c, pi, 0)))[1] for c in range(1, NC)]
    return {"bpq": pq(g, metrics.remap_label(pi))[0][2], "empty": g.max() == 0, "stats": stats}


def aggregate(rows, fold, prior):
    s = np.array([r["stats"] for r in rows], np.float64).sum(0)
    dq = s[:, 0] / (s[:, 0] + 0.5 * s[:, 1] + 0.5 * s[:, 2] + 1.0e-6)
    q = dq * (s[:, 3] / (s[:, 0] + 1.0e-6))
    bpq = np.array([r["bpq"] for r in rows], np.float64)
    return {"bPQ": float(bpq.mean()), "mPQ+": float(q.mean()), **{f"PQ+_{n}": float(v) for n, v in zip(CLASSES, q)},
            "empty_gt": int(sum(r["empty"] for r in rows)), "per_image_bPQ": bpq.tolist()}


def majority(inst, cls):
    n = int(inst.max())
    cnt = np.bincount(inst.ravel().astype(np.int64) * NC + cls.ravel(), minlength=(n + 1) * NC).reshape(n + 1, NC)[:, 1:]
    lut = np.where(cnt.sum(1) > 0, cnt.argmax(1) + 1, 0).astype(np.uint8)
    lut[0] = 0
    return lut[inst]


def find(src, name):
    hits = glob.glob(os.path.join(src, "**", name), recursive=True)
    assert len(hits) == 1, (name, hits)
    return hits[0]


def prepare(src, dst):
    img, lab = np.load(find(src, "images.npy"), mmap_mode="r"), np.load(find(src, "labels.npy"), mmap_mode="r")
    with open(find(src, "patch_info.csv")) as f:
        patches = [r[0] for r in csv.reader(f) if r][-len(img):]
    with open(find(src, "info.csv")) as f:
        rows = list(csv.DictReader(f))
    key = {k.lower(): k for k in rows[0]}
    split = {r[key["filename"]]: int(r[key["split"]]) for r in rows}
    src_of = [max((s for s in split if p.startswith(s + "-") or p.startswith(s + "_")), key=len) for p in patches]
    assert len(patches) == len(img) == len(lab)
    for k in (1, 2, 3):
        sel = [j for j, s in enumerate(src_of) if split[s] == k]
        inst, cls = lab[sel, ..., 0].astype(np.int32), lab[sel, ..., 1].astype(np.uint8)
        typ = np.stack([majority(i, c) for i, c in zip(inst, cls)])
        arrays = {"img": np.ascontiguousarray(img[sel]), "inst": inst, "type": typ}
        if (np.where(inst > 0, cls, 0) != typ).any():
            arrays["gt_type"] = cls
        write(os.path.join(dst, f"lizard_{k}"), [patches[j] for j in sel], arrays)
        print(f"lizard_{k}: {len(sel)} patches from {len({src_of[j] for j in sel})} images, {sum(len(np.unique(i)) - 1 for i in inst)} nuclei,"
              f" type map {'not ' if 'gt_type' in arrays else ''}constant per nucleus", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("src")
    cli.add_argument("dst")
    a = cli.parse_args()
    prepare(a.src, a.dst)

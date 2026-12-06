import argparse
import csv
import json
import os

import numpy as np
from scipy.spatial import cKDTree


TUMOURS = ("canine cutaneous mast cell tumor", "canine lung cancer", "canine lymphoma", "canine soft tissue sarcoma", "human breast cancer",
           "human melanoma", "human neuroendocrine tumor")
GRID = np.arange(0.5, 1, 0.01)
RADIUS = 7.5e-3
LOOKALIKE, MITOTIC = 1, 2
FOLDS = 5
SHOW = ("F1", "P", "R", "threshold", "F1_type_mean")


def hits(g, d):
    if not len(g) or not len(d):
        return 0, len(d), len(g)
    taken, tp = np.zeros(len(d), bool), 0
    for q, near in zip(g, cKDTree(d).query_ball_point(g, RADIUS)):
        near = np.asarray(near, np.int64)
        for k in near[np.argsort(np.linalg.norm(d[near] - q, axis=1), kind="stable")]:
            if not taken[k]:
                taken[k], tp = True, tp + 1
                break
    return tp, len(d) - tp, len(g) - tp


def score(gt, pred):
    sp = np.asarray(gt["spacing"], np.float64)
    c = pred["cells"]
    g, d, p = np.asarray(gt["mf"], np.float64).reshape(-1, 2) * sp, c[:, :2] * sp, c[:, 4 + MITOTIC]
    return np.array([hits(g, d[p > t]) for t in GRID], np.int64)


def f1(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6), tp / (tp + fp + 1e-6), tp / (tp + fn + 1e-6)


def aggregate(rows, fold, prior):
    c, tissue = np.array(rows), np.asarray(fold["tissue"])
    curve = f1(c.sum(0))[0]
    i = int(np.argmax(curve)) if prior is None else int(np.argmin(np.abs(GRID - prior["threshold"])))
    out = dict(zip(("F1", "P", "R"), map(float, f1(c[:, i].sum(0)))), threshold=float(GRID[i]), n_mf=int(c[:, 0, [0, 2]].sum()))
    for k, name in enumerate(TUMOURS):
        if (tissue == k).any():
            out.update({f"{m}_{name.replace(' ', '_')}": float(v) for m, v in zip(("F1", "P", "R"), f1(c[tissue == k, i].sum(0)))})
    out["F1_type_mean"] = float(np.mean([v for k, v in out.items() if k.startswith("F1_") and k[3:].replace("_", " ") in TUMOURS]))
    out["F1_by_threshold"] = curve.tolist()
    return out


def spacing(path):
    import tifffile
    with tifffile.TiffFile(path) as t:
        tags = t.pages[0].tags
        mm = {2: 25.4, 3: 10.0}[int(tags["ResolutionUnit"].value)]
        return np.array([mm * tags[k].value[1] / tags[k].value[0] for k in ("XResolution", "YResolution")])


def pixels(path):
    import tifffile
    with tifffile.TiffFile(path) as t:
        return np.ascontiguousarray(t.pages[0].asarray()[..., :3])


def prepare(meta, images, dst, limit):
    with open(os.path.join(meta, "repo", "databases", "MIDOG++.json")) as f:
        coco = json.load(f)
    with open(os.path.join(meta, "repo", "datasets_xvalidation.csv")) as f:
        tumour = {f"{int(r['Slide']):03d}.tiff": TUMOURS.index(r["Tumor"]) for r in csv.DictReader(f, delimiter=";")}
    with open(os.path.join(meta, "midogpp_folds.json")) as f:
        folds = json.load(f)
    name = {im["id"]: im["file_name"] for im in coco["images"]}
    pts = {}
    for a in coco["annotations"]:
        x1, y1, x2, y2 = a["bbox"]
        pts.setdefault(name[a["image_id"]], []).append(((x1 + x2) / 2, (y1 + y2) / 2, MITOTIC if a["category_id"] == 1 else LOOKALIKE))
    parts = {**{f"midog_cv{k}": folds["folds"][k]["valid"] for k in range(FOLDS)}, "midog_test": folds["test"]}
    for part, slides in parts.items():
        slides, d = slides[:limit or None], os.path.join(dst, part)
        keys = ("img", "mf", "spacing") if part == "midog_test" else ("img", "mf", "spacing", "pts")
        for k in keys:
            os.makedirs(os.path.join(d, k), exist_ok=True)
        for j, s in enumerate(slides):
            p = np.array(pts.get(s, []), np.float64).reshape(-1, 3)
            out = {k: os.path.join(d, k, f"{j}.npy") for k in keys}
            if "pts" in out and not os.path.exists(out["pts"]):
                np.save(out["pts"], p)
            if os.path.exists(out["img"]) or not os.path.exists(os.path.join(images, s)):
                continue
            np.save(out["img"], pixels(os.path.join(images, s)))
            np.save(out["mf"], p[p[:, 2] == MITOTIC, :2])
            np.save(out["spacing"], spacing(os.path.join(images, s)))
        np.save(os.path.join(d, "tissue.npy"), np.array([tumour[s] for s in slides], np.int64))
        with open(os.path.join(d, "names.txt"), "w") as f:
            f.write("\n".join(slides))
        done = sum(os.path.exists(os.path.join(d, "img", f"{j}.npy")) for j in range(len(slides)))
        print(f"{part}: {done} of {len(slides)} slides, {sum(sum(c == MITOTIC for *_, c in pts.get(s, [])) for s in slides)} mitotic figures, "
              f"{sum(sum(c == LOOKALIKE for *_, c in pts.get(s, [])) for s in slides)} look-alikes", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("meta")
    cli.add_argument("images")
    cli.add_argument("dst")
    cli.add_argument("--limit", type=int, default=0)
    a = cli.parse_args()
    prepare(a.meta, a.images, a.dst, a.limit)

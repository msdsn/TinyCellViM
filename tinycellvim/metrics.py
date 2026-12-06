import warnings

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

CLASSES = ("Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial")
RADIUS = 12
NT = len(CLASSES) + 1


def remap_label(x):
    u, inv = np.unique(x, return_inverse=True)
    inv = inv.reshape(x.shape).astype(np.int32)
    if u[0] != 0:
        inv += 1
    return inv


def pq(true, pred):
    nt, npd = int(true.max()), int(pred.max())
    tp, sum_iou = 0, 0.0
    if nt > 0 and npd > 0:
        cont = np.bincount(true.ravel().astype(np.int64) * (npd + 1) + pred.ravel(), minlength=(nt + 1) * (npd + 1)).reshape(nt + 1, npd + 1)
        inter = cont[1:, 1:].astype(np.float64)
        union = cont.sum(1)[1:, None] + cont.sum(0)[None, 1:] - inter
        iou = np.where(inter > 0, inter / np.maximum(union, 1), 0.0)
        m = iou > 0.5
        tp, sum_iou = int(m.sum()), float(iou[m].sum())
    dq = tp / (tp + 0.5 * (npd - tp) + 0.5 * (nt - tp) + 1.0e-6)
    return dq * (sum_iou / (tp + 1.0e-6))


def nuclei(inst, type_map):
    ids, types, centroids = [], [], []
    for i in np.unique(inst)[1:]:
        m = inst == i
        rows, cols = np.where(np.any(m, axis=1))[0], np.where(np.any(m, axis=0))[0]
        rmin, rmax, cmin, cmax = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        crop = m[rmin:rmax, cmin:cmax].astype(np.uint8)
        contour = np.squeeze(cv2.findContours(crop, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0][0].astype("int32"))
        if contour.ndim != 2 or contour.shape[0] < 3:
            continue
        mo = cv2.moments(crop)
        t, n = np.unique(type_map[rmin:rmax, cmin:cmax][crop > 0], return_counts=True)
        t = t[np.argsort(-n, kind="stable")]
        ids.append(i)
        types.append(t[1] if t[0] == 0 and len(t) > 1 else t[0])
        centroids.append((mo["m10"] / mo["m00"] + cmin, mo["m01"] / mo["m00"] + rmin))
    return np.array(ids, np.int64), np.array(types, np.int64), np.array(centroids, np.float64).reshape(-1, 2)


def detection_counts(gt, pred, nt=NT):
    (_, tt, tc), (_, pt, pc) = gt, pred
    if len(tc) == 0:
        tc, tt = np.array([[0, 0]]), np.array([0])
    if len(pc) == 0:
        pc, pt = np.array([[0, 0]]), np.array([0])
    d = cdist(tc, pc, metric="euclidean")
    ia, ib = linear_sum_assignment(d)
    ok = d[ia, ib] <= RADIUS
    pa, pb = ia[ok], ib[ok]
    m = np.zeros((nt, nt), np.int64)
    np.add.at(m, (tt[pa], pt[pb]), 1)
    return np.concatenate([m.ravel(), np.bincount(np.delete(tt, pa), minlength=nt), np.bincount(np.delete(pt, pb), minlength=nt)])


def score_image(gt_inst, gt_type, inst, types, nt=NT):
    lut = np.zeros(int(inst.max()) + 1, np.int64)
    for k, t in types.items():
        lut[k] = t
    ptype = lut[inst]
    pred = np.where(ptype > 0, inst, 0)
    g, p = remap_label(gt_inst), remap_label(pred)
    pq_c = []
    for c in range(1, nt):
        gc = remap_label(np.where(gt_type == c, gt_inst, 0))
        pc = remap_label(np.where(ptype == c, pred, 0))
        pq_c.append(pq(gc, pc) if gc.max() > 0 else np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mpq = np.nanmean(pq_c)
    gb, pb = gt_inst > 0, pred > 0
    den = int(gb.sum()) + int(pb.sum())
    dice = 2.0 * int((gb & pb).sum()) / den if den else np.nan
    return {"bpq": pq(g, p) if g.max() > 0 else np.nan, "mpq": mpq, "pq_c": pq_c, "dice": dice,
            "det": detection_counts(nuclei(gt_inst, gt_type), nuclei(pred, ptype), nt)}


def detection(C, classes=CLASSES):
    nt = len(classes) + 1
    C = np.asarray(C)
    m = C[:nt * nt].reshape(nt, nt)
    ut, up = C[nt * nt:nt * nt + nt], C[nt * nt + nt:]
    tp, fp, fn = m.sum(), up.sum(), ut.sum()
    out = {"P": tp / (tp + fp), "R": tp / (tp + fn), "F1": 2 * tp / (2 * tp + fp + fn)}
    for t, name in enumerate(classes, 1):
        a = m[t, t]
        fpt, fnt = m[:, t].sum() - a, m[t, :].sum() - a
        out[f"P_{name}"] = a / (a + 2 * fpt + up[t])
        out[f"R_{name}"] = a / (a + 2 * fnt + ut[t])
        out[f"F1_{name}"] = 2 * a / (2 * a + 2 * fpt + 2 * fnt + up[t] + ut[t])
    out["F1_class_mean"] = np.mean([out[f"F1_{name}"] for name in classes])
    return {k: float(v) for k, v in out.items()}


def tissue_mean(values, tissue):
    v = np.asarray(values, np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return float(np.nanmean([np.nanmean(v[tissue == k]) for k in np.unique(tissue) if np.isfinite(v[tissue == k]).any()]))


def summarize(rows, tissue, classes=CLASSES):
    bpq = np.array([r["bpq"] for r in rows], np.float64)
    mpq = np.array([r["mpq"] for r in rows], np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        out = {"bPQ": tissue_mean(bpq, tissue), "mPQ": tissue_mean(mpq, tissue),
               "bPQ_image_mean": float(np.nanmean(bpq)), "mPQ_image_mean": float(np.nanmean(mpq))}
    out.update(detection(np.sum([r["det"] for r in rows], 0), classes))
    if all("dice" in r for r in rows):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            out["Dice"] = float(np.nanmean([r["dice"] for r in rows]))
    out["per_image_bPQ"] = bpq.tolist()
    out["per_image_mPQ"] = mpq.tolist()
    return out


SHOW = ("bPQ", "mPQ", "F1")


def score(gt, pred):
    return score_image(np.asarray(gt["inst"]), np.asarray(gt["type"]), pred["inst"], pred["types"])


def aggregate(rows, fold, prior):
    return summarize(rows, np.asarray(fold["tissue"]))

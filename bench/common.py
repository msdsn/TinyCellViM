import os

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

UNMATCHED = 1e6


def match(a, b, r):
    a, b = np.asarray(a, np.float64).reshape(-1, 2), np.asarray(b, np.float64).reshape(-1, 2)
    na, nb = len(a), len(b)
    near = cKDTree(b).query_ball_point(a, r) if na and nb else []
    i = np.repeat(np.arange(len(near)), [len(x) for x in near]).astype(np.int64)
    j = np.concatenate([np.asarray(x, np.int64) for x in near] + [np.zeros(0, np.int64)])
    if not len(i):
        return i, j
    w = np.concatenate([np.linalg.norm(a[i] - b[j], axis=1) + 1.0, np.full(na + nb, UNMATCHED), np.ones(len(i))])
    rows = np.concatenate([i, np.arange(na), na + np.arange(nb), na + j])
    cols = np.concatenate([j, nb + np.arange(na), np.arange(nb), nb + i])
    ri, ci = min_weight_full_bipartite_matching(coo_matrix((w, (rows, cols)), shape=(na + nb, na + nb)).tocsr())
    keep = (ri < na) & (ci < nb)
    return ri[keep].astype(np.int64), ci[keep].astype(np.int64)


def write(d, names, arrays):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "names.txt"), "w") as f:
        f.write("\n".join(names))
    for k, v in arrays.items():
        if isinstance(v, np.ndarray) or len({np.shape(a) for a in v}) == 1:
            np.save(os.path.join(d, f"{k}.npy"), np.asarray(v))
        else:
            os.makedirs(os.path.join(d, k), exist_ok=True)
            for j, a in enumerate(v):
                np.save(os.path.join(d, k, f"{j}.npy"), a)


def resize(a, shape, method):
    return np.asarray(Image.fromarray(a).resize(shape[::-1], method))


def overlap(t, p):
    nt, npd = int(t.max()), int(p.max())
    c = np.bincount(t.ravel().astype(np.int64) * (npd + 1) + p.ravel(), minlength=(nt + 1) * (npd + 1)).reshape(nt + 1, npd + 1)
    inter = c[1:, 1:].astype(np.float64)
    at, ap = c[1:].sum(1), c[:, 1:].sum(0)
    return inter, at[:, None] + ap[None] - inter, at, ap


def pq(t, p):
    inter, union, _, _ = overlap(t, p)
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=inter > 0)
    m = iou > 0.5
    tp, s = int(m.sum()), float(iou[m].sum())
    fp, fn = inter.shape[1] - tp, inter.shape[0] - tp
    dq, sq = tp / (tp + 0.5 * fp + 0.5 * fn + 1.0e-6), s / (tp + 1.0e-6)
    return [dq, sq, dq * sq], [tp, fp, fn, s]


def dice(t, p):
    t, p = t > 0, p > 0
    return float(2.0 * (t & p).sum() / (t.sum() + p.sum()))


def lut_of(pred):
    lut = np.zeros(max(int(pred["inst"].max()), max(pred["types"], default=0)) + 1, np.int64)
    for k, c in pred["types"].items():
        lut[k] = c
    return lut

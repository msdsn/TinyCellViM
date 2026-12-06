import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

from .hover import KERNEL, logit
from .metrics import NT


def energy(hv):
    h = cv2.normalize(hv[0].astype(np.float32), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    v = cv2.normalize(hv[1].astype(np.float32), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sh = 1 - cv2.normalize(cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=21), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sv = 1 - cv2.normalize(cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=21), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    return np.maximum(sh, sv)


def label4(mask):
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=4, ltype=cv2.CV_32S)[1]


def fill_holes(m):
    bg = (m == 0).astype(np.uint8)
    lab = cv2.connectedComponents(bg, connectivity=4, ltype=cv2.CV_32S)[1]
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    keep = np.zeros(lab.max() + 1, bool)
    keep[edge] = True
    keep[0] = True
    return (m != 0) | ~keep[lab]


def drop_small(lab, min_size):
    lab[np.bincount(lab.ravel())[lab] < min_size] = 0
    return lab


def instances(npd, hv, fg, marker, min_size):
    e = energy(hv)
    lab = label4(npd > logit(fg))
    blb = drop_small(lab, min_size)
    blb[blb > 0] = 1
    overall = e - (1 - blb)
    overall[overall < 0] = 0
    dist = -cv2.GaussianBlur((1.0 - overall) * blb, (3, 3), 0)
    m = blb - np.array(overall >= marker, dtype=np.int32)
    m[m < 0] = 0
    m = cv2.morphologyEx(fill_holes(m).astype("uint8"), cv2.MORPH_OPEN, KERNEL)
    mk = drop_small(label4(m), min_size)
    return watershed(dist, markers=mk, mask=blb).astype(np.int32)


def majority(inst, typ):
    n = int(inst.max())
    if n == 0:
        return {}
    hist = np.bincount(inst.ravel().astype(np.int64) * NT + typ.ravel(), minlength=(n + 1) * NT).reshape(n + 1, NT)
    out = {}
    for i, sl in enumerate(ndimage.find_objects(inst), 1):
        if sl is None:
            continue
        crop = (inst[sl] == i).astype(np.uint8)
        c = np.squeeze(cv2.findContours(crop, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0][0])
        if c.ndim != 2 or c.shape[0] < 3:
            continue
        h = hist[i]
        t = int(np.argmax(h))
        if t == 0 and (h[1:] > 0).any():
            t = 1 + int(np.argmax(h[1:]))
        out[i] = t
    return out


def readout(o, post):
    inst = instances(o["npd"], o["hv"], *post)
    return inst, majority(inst, o["type"])

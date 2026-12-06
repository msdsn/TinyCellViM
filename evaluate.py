import argparse
import importlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
import scipy
import skimage
import torch

from tinycellvim import data, hover, metrics
from tinycellvim.model import HoVer, build

BATCH = 16
CHUNK = 8192
MARGIN = 8
READOUT = CELLS = FOLD = SCORER = None
MAPS = True


def device():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment(dev):
    return {"gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu", "torch": torch.__version__, "numpy": np.__version__,
            "opencv": cv2.__version__, "scipy": scipy.__version__, "skimage": skimage.__version__}


def splits(cfg):
    return {int(k): v for k, v in cfg["splits"].items()} if cfg["splits"] else data.SPLITS


def scorer(cfg):
    return metrics if cfg["dataset"] == "pannuke" else importlib.import_module(f"bench.{cfg['dataset']}")


def stitch(parts, shape):
    if len(parts) == 1:
        return parts[0][:3]
    inst = np.zeros(shape, np.int32)
    types, rows, n = {}, [], 0
    for t_inst, t_types, c, (y0, x0, ylo, yhi, xlo, xhi) in parts:
        h, w = t_inst.shape
        x, y = c[:, 0] + x0, c[:, 1] + y0
        win = inst[y0:y0 + h, x0:x0 + w]
        clash = np.bincount(t_inst.ravel(), (win > 0).ravel(), len(c) + 1)[1:]
        own = (x >= max(xlo - MARGIN, x0)) & (x < min(xhi + MARGIN, x0 + w)) & (y >= max(ylo - MARGIN, y0)) & (y < min(yhi + MARGIN, y0 + h))
        keep = np.flatnonzero(own & (clash <= 0.5 * c[:, 3]))
        lut = np.zeros(len(c) + 1, np.int32)
        lut[keep + 1] = np.arange(n + 1, n + len(keep) + 1)
        new = lut[t_inst]
        free = (new > 0) & (win == 0)
        win[free] = new[free]
        types.update({n + 1 + i: t_types.get(int(k) + 1, 0) for i, k in enumerate(keep)})
        rows.append(np.column_stack([x[keep], y[keep], c[keep, 2:]]))
        n += len(keep)
    rows = np.concatenate(rows)
    rows[:, 3] = np.bincount(inst.ravel(), minlength=n + 1)[1:]
    return inst, types, rows


def score(task):
    j, tiles, shape = task
    parts, t = [], 0.0
    for o, win in tiles:
        t0 = time.perf_counter()
        inst, types = READOUT(o)
        t += time.perf_counter() - t0
        parts.append((inst, types, None if CELLS is None else CELLS(o, inst, types), win))
    inst, types, cells = stitch(parts, shape)
    types = {k: c for k, c in types.items() if k <= inst.max()}
    lut = np.zeros(int(inst.max()) + 1, np.uint8)
    for k, c in types.items():
        lut[k] = c
    row = SCORER.score({k: v[j] for k, v in FOLD.items()}, {"inst": inst, "types": types, "cells": cells})
    if not MAPS:
        return row, None, None, t, cells
    return row, inst.astype(np.uint16 if inst.max() < 65536 else np.int32), lut[inst], t, cells


def layout(fold, tile, stride):
    out = []
    for j in range(len(fold["img"])):
        H, W = fold["img"][j].shape[:2]
        out.append([(y, x, ylo, yhi, xlo, xhi) for y, ylo, yhi in data.windows(H, tile, stride) for x, xlo, xhi in data.windows(W, tile, stride)])
    return out


def evaluate(model, fold, dev, workers, readout, post, stride=None, scoring=metrics, prior=None, maps=True, raw=True):
    global READOUT, CELLS, FOLD, SCORER, MAPS
    model.eval()
    T = model.cfg.tile
    wins = layout(fold, T, stride or T)
    single = all(len(w) == 1 for w in wins)
    chunks, size = [[]], 0
    for j, w in enumerate(wins):
        if chunks[-1] and size + len(w) > CHUNK:
            chunks.append([])
            size = 0
        chunks[-1].append(j)
        size += len(w)
    tissue = np.asarray(fold["tissue"])
    summary, rows, kept = {}, [], []
    t0 = time.time()
    t_fwd = 0.0
    cv2.setNumThreads(0)
    for chunk in chunks:
        jobs = [(j, w) for j in chunk for w in wins[j]]
        maps_c = []
        t1 = time.time()
        with torch.no_grad():
            for s in range(0, len(jobs), BATCH):
                img = np.stack([fold["img"][j][y:y + T, x:x + T] for j, (y, x, *_) in jobs[s:s + BATCH]])
                with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                    out = model(data.inputs(img, dev))
                maps_c.append(model.export(out))
        t_fwd += time.time() - t1
        m = {k: np.concatenate([o.pop(k) for o in maps_c]) for k in list(maps_c[0])}
        tasks, i = [], 0
        for j in chunk:
            tasks.append((j, [({k: v[i + t] for k, v in m.items()}, w) for t, w in enumerate(wins[j])], fold["img"][j].shape[:2]))
            i += len(wins[j])
        if isinstance(model, HoVer) and "post" not in summary:
            if post is None:
                assert single and len(chunks) == 1
                args = [(tk[1][0][0], np.asarray(fold["inst"][tk[0]]), np.asarray(fold["type"][tk[0]])) for tk in tasks]
                with ProcessPoolExecutor(workers, mp.get_context("fork")) as pool:
                    post, table = hover.tune(np.stack(list(pool.map(hover.grid_image, *zip(*args)))), tissue)
                summary["grid"] = table.tolist()
            summary["post"] = post
            readout = partial(readout, post=post)
        READOUT, FOLD, SCORER, MAPS = readout, fold, scoring, maps
        CELLS = None if single and scoring is metrics else model.cells
        with ProcessPoolExecutor(workers, mp.get_context("fork")) as pool:
            rows += list(pool.map(score, tasks))
        if single and raw:
            kept.append(m)
    summary.update(scoring.aggregate([r[0] for r in rows], fold, prior))
    summary.update(t_eval_s=round(time.time() - t0, 1), ms_per_img_fwd=round(1000 * t_fwd / len(wins), 3),
                   ms_per_img_post=round(1000 * float(np.mean([r[3] for r in rows])), 2))
    dump = {k: np.concatenate([m[k] for m in kept]) for k in kept[0]} if single and kept else {}
    if maps:
        inst, ptype = [r[1] for r in rows], [r[2] for r in rows]
        if len({a.shape for a in inst}) == 1:
            dump.update(inst=np.stack(inst), ptype=np.stack(ptype))
        else:
            dump.update({f"{k}_{j}": a for k, v in (("inst", inst), ("ptype", ptype)) for j, a in enumerate(v)})
    if scoring is not metrics:
        dump["cells"] = np.concatenate([np.column_stack([np.full(len(r[4]), j), r[4]]) for j, r in enumerate(rows)])
    return summary, dump


def run(model, cfg, split, root, out, dev, workers, readout, post):
    res, prior, scoring = {}, None, scorer(cfg)
    for role, fold in zip(("val", "test"), splits(cfg)[split][1:]):
        if fold is None:
            continue
        summary, dump = evaluate(model, data.load_fold(root, fold), dev, workers, readout, post, cfg["infer_stride"], scoring, prior, cfg["dump_maps"],
                                 cfg["dump_raw"])
        post, prior = summary.get("post"), summary
        np.savez_compressed(os.path.join(out, f"{role}.npz"), **dump)
        del dump
        res[role] = {"fold": fold, **summary}
        print(f"[eval] {role} fold {fold}: " + " ".join(f"{k} {summary[k]:.4f}" for k in scoring.SHOW) + f" ({summary['t_eval_s']}s)", flush=True)
    return res


def load(ckpt, config=None):
    from train import DEFAULTS
    run_dir = os.path.dirname(ckpt or "")
    own = os.path.join(run_dir, "config.json")
    cfg = dict(DEFAULTS)
    for p in ([own] if config is None or (ckpt and os.path.exists(own)) else []) + ([config] if config else []):
        with open(p) as f:
            cfg.update(json.load(f))
    torch.manual_seed(cfg["seed"])
    model = build({**cfg, "weights": None})
    post = None
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        prior = os.path.join(run_dir, "result.json")
        if os.path.exists(prior):
            with open(prior) as f:
                post = json.load(f).get("val", {}).get("post")
    return cfg, model, post


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--post", help="fixed HoVer post-processing 'fg,marker,min_size' instead of the run's val-tuned one")
    a = ap.parse_args()
    cfg, model, post = load(a.ckpt, a.config)
    if a.post:
        fg, mk, ms = a.post.split(",")
        post = (float(fg), float(mk), int(ms))
    if a.split not in splits(cfg):
        ap.error(f"split {a.split} not in {sorted(splits(cfg))}")
    hover.NT_TUNE = model.cfg.num_types
    data.DISK = cfg["disk"] / 2
    dev = device()
    model.to(dev)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    res = {"ckpt": a.ckpt, "split": a.split, "config": cfg, "env": environment(dev),
           **run(model, cfg, a.split, a.data, a.out, dev, a.workers, model.readout, post)}
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()

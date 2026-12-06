import argparse
import contextlib
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import threading
import time
from collections import deque

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from tinycellvim import fastpost
from tinycellvim.deploy import aligned
from tinycellvim.model import build

POST_TCV = (0.5, 0.5, 20)
TILE, STRIDE, CORE = 256, 224, 16
BLOCK = 8
COMPILE_MODE = "reduce-overhead"
W = {}


def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def summ(sec):
    v = np.asarray(sec, np.float64) * 1000
    return None if v.size == 0 else {"median": r3(np.median(v)), "mean": r3(v.mean()), "p10": r3(np.percentile(v, 10)),
                                     "p90": r3(np.percentile(v, 90)), "n": int(v.size)}


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def half(dev):
    return torch.bfloat16 if dev.type == "cuda" else None


def amp(dev, prec):
    return contextlib.nullcontext() if prec == "fp32" else torch.autocast(dev.type, half(dev))


def run_prec(dev):
    return "half" if dev.type == "cuda" else "fp32"


def ctx():
    return mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")


def host(dev):
    cpu = platform.processor()
    with contextlib.suppress(OSError), open("/proc/cpuinfo") as f:
        cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), cpu)
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    gpu = torch.cuda.get_device_name() if dev.type == "cuda" else None
    return {"device": dev.type, "gpu": gpu, "cpu": cpu, "logical_cpus": os.cpu_count(), "torch": torch.__version__, "numpy": np.__version__,
            "opencv": cv2.__version__, "python": platform.python_version(), "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def normalized(u8):
    return (u8.permute(0, 3, 1, 2).float() / 255.0 - 0.5) / 0.5


def export_tcv(out):
    lg = out["np"].float()
    return {"npd": (lg[:, 1] - lg[:, 0]).cpu().numpy(), "hv": out["hv"].float().cpu().numpy(), "type": out["nc"].argmax(1).to(torch.uint8).cpu().numpy()}


def tcv_net(ckpt):
    torch.manual_seed(0)
    m = build({"model": {"encoder": "tinyvim_s", "links": "seg"}, "weights": None})
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return m.eval().requires_grad_(False)


def make_model(ckpt, dev):
    net = tcv_net(ckpt)
    run = aligned(net).to(dev, memory_format=torch.channels_last)
    fn = torch.compile(run, mode=COMPILE_MODE)
    return net, run, fn


def fwd(fn, x, dev, prec):
    x = x.contiguous(memory_format=torch.channels_last)
    with torch.no_grad(), amp(dev, prec):
        return fn(x)


def flops(fn):
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        fn()
    return fc.get_total_flops()


def cost(net, tiles, dev, bs):
    n = sum(p.numel() for p in net.parameters())
    net.to("cpu")
    x = normalized(torch.from_numpy(tiles[:1]))
    tot = flops(lambda: net(x))
    enc = flops(lambda: net.encoder(x))
    r = {"params_M": r3(n / 1e6), "GFLOPs": r3(tot / 1e9), "GMAC": r3(tot / 2e9), "weights_fp16_MB": r3(n * 2 / 1e6),
         "encoder_params_M": r3(sum(p.numel() for p in net.encoder.parameters()) / 1e6), "encoder_GFLOPs": r3(enc / 1e9),
         "decoder_GFLOPs": r3((tot - enc) / 1e9)}
    net.to(dev)
    if dev.type == "cuda":
        run = aligned(net).to(dev, memory_format=torch.channels_last)
        r["peak_memory_GB"] = {}
        for b in (1, bs):
            xb = normalized(torch.from_numpy(tiles[:b]).to(dev))
            export_tcv(fwd(run, xb, dev, "half"))
            sync(dev)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            static = torch.cuda.memory_allocated()
            export_tcv(fwd(run, xb, dev, "half"))
            sync(dev)
            r["peak_memory_GB"][str(b)] = r3((torch.cuda.max_memory_allocated() - static) / 1e9)
    return r


def speed(fn, tiles, dev, bs, prec, warmup, iters):
    xs = [normalized(torch.from_numpy(np.ascontiguousarray(tiles[(k * bs) % len(tiles):][:bs])).to(dev)) for k in range(3)]
    xs = [x for x in xs if x.shape[0] == bs] or [normalized(torch.from_numpy(tiles[:bs]).to(dev))]
    net, exp = [], []
    for it in range(warmup + iters):
        sync(dev)
        t0 = time.perf_counter()
        out = fwd(fn, xs[it % len(xs)], dev, prec)
        sync(dev)
        t1 = time.perf_counter()
        export_tcv(out)
        if it >= warmup:
            net.append((t1 - t0) / bs)
            exp.append((time.perf_counter() - t1) / bs)
    return {"network_ms_per_tile": summ(net), "maps_to_host_ms_per_tile": summ(exp), "tiles_per_s": r3(1.0 / np.median(net)), "bs": bs,
            "precision": prec if prec == "fp32" else str(half(dev)).replace("torch.", ""), "iters": iters}


def winit(maps_path):
    cv2.setNumThreads(1)
    with contextlib.suppress(ImportError):
        from threadpoolctl import threadpool_limits
        W["limits"] = threadpool_limits(1)
    W["maps"] = {k: np.load(os.path.join(maps_path, f"{k}.npy"), mmap_mode="r") for k in ("npd", "hv", "type")} if maps_path else None
    W["post"] = {"tcv": lambda o: fastpost.readout(o, POST_TCV)}


def tile_maps(i):
    m = W["maps"]
    return {"npd": np.asarray(m["npd"][i]), "hv": np.asarray(m["hv"][i]), "type": np.asarray(m["type"][i])}


def run_tiles(args):
    name, idx = args
    f, c0 = W["post"][name], time.process_time()
    for i in idx:
        f(tile_maps(i))
    return len(idx), time.process_time() - c0


def pool(k, maps_path):
    return ctx().Pool(k, winit, (maps_path,))


class GPUUtil:
    def __init__(self, dev):
        self.samples, self.done, self.thread = [], threading.Event(), None
        if dev.type == "cuda":
            with contextlib.suppress(Exception):
                torch.cuda.utilization()
                self.thread = threading.Thread(target=self.run, daemon=True)
                self.thread.start()

    def run(self):
        while not self.done.wait(0.05):
            self.samples.append(float(torch.cuda.utilization()))

    def stop(self):
        self.done.set()
        if self.thread:
            self.thread.join(5)
        return r3(np.mean(self.samples)) if self.samples else None


def budget(fn, tiles, k, a, dev, maps_path, batches):
    bs, n = a.bs, len(tiles)
    hosts = [torch.from_numpy(np.ascontiguousarray(np.resize(np.arange(n), (b + 1) * bs)[b * bs:(b + 1) * bs])) for b in range(4)]
    imgs = [torch.from_numpy(tiles[h.numpy()]) for h in hosts]
    if dev.type == "cuda":
        imgs = [x.pin_memory() for x in imgs]
    pend, st = deque(), {"tiles": 0, "cpu": 0.0}

    def drain(limit):
        while len(pend) > limit:
            for r in pend.popleft():
                c, s = r.get(600)
                st["tiles"] += c
                st["cpu"] += s

    with contextlib.closing(pool(k, maps_path)) as p:
        p.map(run_tiles, [("tcv", [0])] * k, chunksize=1)

        def go(nb):
            for b in range(nb):
                out = fwd(fn, normalized(imgs[b % 4].to(dev, non_blocking=True)), dev, run_prec(dev))
                export_tcv(out)
                idx = hosts[b % 4].tolist()
                cs = max(1, bs // (2 * k))
                drain(2 * k)
                pend.append([p.apply_async(run_tiles, (("tcv", idx[j:j + cs]),)) for j in range(0, bs, cs)])
            drain(0)

        go(2)
        st.update(tiles=0, cpu=0.0)
        util = GPUUtil(dev)
        t0 = time.perf_counter()
        go(batches)
        wall = time.perf_counter() - t0
        g = util.stop()
    return {"workers": k, "precision": run_prec(dev), "bs": bs, "tiles_per_s": r3(batches * bs / wall), "tiles": batches * bs, "wall_s": r3(wall),
            "workers_busy": r3(st["cpu"] / (k * wall)), "gpu_util": g}


def rinit(path):
    import openslide
    cv2.setNumThreads(1)
    W["slide"] = openslide.OpenSlide(path)


def read_block(args):
    x, y, w, h = args
    t0 = time.perf_counter()
    rgba = np.asarray(W["slide"].read_region((x, y), 0, (w, h)))
    rgb = np.where(rgba[..., 3:] == 0, 255, rgba[..., :3]).astype(np.uint8)
    return x, y, rgb, time.perf_counter() - t0


def wsi_post(args):
    x0, y0, o = args
    t0 = time.perf_counter()
    inst, types = W["post"]["tcv"](o)
    n = int(inst.max())
    if n == 0:
        return np.zeros((0, 3), np.int32), time.perf_counter() - t0
    lab = inst.ravel()
    ys, xs = np.indices(inst.shape)
    cnt = np.bincount(lab, minlength=n + 1)[1:]
    ok = cnt > 0
    cx = np.bincount(lab, xs.ravel(), n + 1)[1:][ok] / cnt[ok]
    cy = np.bincount(lab, ys.ravel(), n + 1)[1:][ok] / cnt[ok]
    ids = np.arange(1, n + 1)[ok]
    keep = (cx >= CORE) & (cx < TILE - CORE) & (cy >= CORE) & (cy < TILE - CORE)
    t = np.array([types.get(int(i), 0) for i in ids[keep]], np.int32)
    return np.column_stack([np.round(cx[keep] + x0).astype(np.int32), np.round(cy[keep] + y0).astype(np.int32), t]), time.perf_counter() - t0


def tissue(slide):
    ds = 32
    W_, H_ = slide.dimensions
    th = np.asarray(slide.get_thumbnail((W_ // ds, H_ // ds)).convert("RGB"))
    sat = cv2.cvtColor(th, cv2.COLOR_RGB2HSV)[..., 1]
    thr, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (sat > max(thr, 20)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    return mask, W_ / th.shape[1], H_ / th.shape[0]


def wsi(fn, a, dev):
    import openslide
    slide = openslide.OpenSlide(a.slide)
    t_all = time.perf_counter()
    mask, sx, sy = tissue(slide)
    t_mask = time.perf_counter() - t_all
    W_, H_ = slide.dimensions
    nx, ny = (W_ - TILE) // STRIDE + 1, (H_ - TILE) // STRIDE + 1

    def has_tissue(i, j):
        x0, y0 = i * STRIDE + CORE, j * STRIDE + CORE
        sub = mask[int(y0 / sy):int(np.ceil((y0 + STRIDE) / sy)), int(x0 / sx):int(np.ceil((x0 + STRIDE) / sx))]
        return sub.size > 0 and sub.mean() > 0.05

    keep = {(i, j) for j in range(ny) for i in range(nx) if has_tissue(i, j)}
    blocks = []
    for bj in range(0, ny, BLOCK):
        for bi in range(0, nx, BLOCK):
            ts = [(i, j) for j in range(bj, min(bj + BLOCK, ny)) for i in range(bi, min(bi + BLOCK, nx)) if (i, j) in keep]
            if ts:
                x, y = bi * STRIDE, bj * STRIDE
                w = min(BLOCK, nx - bi) * STRIDE + (TILE - STRIDE)
                h = min(BLOCK, ny - bj) * STRIDE + (TILE - STRIDE)
                blocks.append(((x, y, w, h), ts))
    ntiles = sum(len(t) for _, t in blocks)
    cells, st = [], {"read": 0.0, "gpu": 0.0, "post": 0.0}
    bs = a.bs
    sp = mp.get_context("spawn")
    with contextlib.closing(sp.Pool(a.readers, rinit, (a.slide,))) as pool_r, \
            contextlib.closing(sp.Pool(a.wsi_workers, winit, (None,))) as pool_p:
        pool_r.map(time.sleep, [0.1] * a.readers, chunksize=1)
        pool_p.map(time.sleep, [0.1] * a.wsi_workers, chunksize=1)
        dummy = torch.full((bs, TILE, TILE, 3), 255, dtype=torch.uint8)
        for _ in range(3):
            export_tcv(fwd(fn, normalized(dummy.to(dev)), dev, run_prec(dev)))
        sync(dev)
        t0 = time.perf_counter()
        rq, pq, buf, done_tiles = deque(), deque(), [], 0
        it = iter(blocks)
        meta = {}

        def refill():
            while len(rq) < 2 * a.readers:
                nxt = next(it, None)
                if nxt is None:
                    return
                meta[nxt[0][:2]] = nxt[1]
                rq.append(pool_r.apply_async(read_block, (nxt[0],)))

        def drain_post(limit):
            while len(pq) > limit:
                c, s = pq.popleft().get(600)
                cells.append(c)
                st["post"] += s

        def gpu(batch):
            imgs = np.stack([b[2] for b in batch])
            if len(batch) < bs:
                imgs = np.concatenate([imgs, np.full((bs - len(batch),) + imgs.shape[1:], 255, np.uint8)])
            imgs = torch.from_numpy(imgs)
            g0 = time.perf_counter()
            o = export_tcv(fwd(fn, normalized(imgs.to(dev)), dev, run_prec(dev)))
            st["gpu"] += time.perf_counter() - g0
            for k, (x, y, _) in enumerate(batch):
                drain_post(4 * a.wsi_workers)
                pq.append(pool_p.apply_async(wsi_post, ((x, y, {"npd": o["npd"][k], "hv": o["hv"][k], "type": o["type"][k]}),)))

        refill()
        while rq:
            x, y, rgb, tr = rq.popleft().get(600)
            st["read"] += tr
            refill()
            for (i, j) in meta.pop((x, y)):
                ox, oy = i * STRIDE - x, j * STRIDE - y
                buf.append((i * STRIDE, j * STRIDE, rgb[oy:oy + TILE, ox:ox + TILE]))
                if len(buf) == bs:
                    gpu(buf)
                    done_tiles += len(buf)
                    buf = []
        if buf:
            gpu(buf)
            done_tiles += len(buf)
        drain_post(0)
        wall = time.perf_counter() - t0
    cells = np.concatenate(cells) if cells else np.zeros((0, 3), np.int32)
    mpp = slide.properties.get("openslide.mpp-x")
    return {"slide": os.path.basename(a.slide), "width": W_, "height": H_, "mpp": float(mpp) if mpp else None,
            "objective": slide.properties.get("openslide.objective-power"), "tissue_tiles": ntiles, "tiles_done": done_tiles,
            "tissue_area_mm2": r3(ntiles * (STRIDE * float(mpp or 0.25) / 1000) ** 2), "nuclei": int((cells[:, 2] > 0).sum()),
            "untyped_instances": int((cells[:, 2] == 0).sum()),
            "nuclei_per_class": np.bincount(cells[:, 2], minlength=6).tolist() if len(cells) else [], "tissue_mask_s": r3(t_mask),
            "wall_s": r3(wall), "total_s": r3(time.perf_counter() - t_all), "tiles_per_s": r3(done_tiles / wall),
            "busy_s": {k: r3(v) for k, v in st.items()}, "readers": a.readers, "post_workers": a.wsi_workers, "bs": bs,
            "precision": "fp32" if run_prec(dev) == "fp32" else str(half(dev)).replace("torch.", "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--slide")
    ap.add_argument("--sections", type=lambda s: s.split(","), default=["cost", "speed", "budget", "wsi"])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--workers", type=lambda s: [int(x) for x in s.split(",")], default=None)
    ap.add_argument("--budget_batches", type=int, default=30)
    ap.add_argument("--readers", type=int, default=4)
    ap.add_argument("--wsi_workers", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cpu":
        torch.set_num_threads(os.cpu_count())
    import torch._dynamo as dynamo
    dynamo.config.automatic_dynamic_shapes = False
    dynamo.config.cache_size_limit = 64
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ncpu = os.cpu_count()
    a.workers = a.workers or sorted({1, max(1, ncpu - 1)})
    a.wsi_workers = a.wsi_workers or max(1, ncpu - a.readers - 1)
    tiles = np.fromfile(a.tiles, np.uint8).reshape(-1, 256, 256, 3)
    res = {"host": host(dev), "args": {k: v for k, v in vars(a).items()}, "tiles": len(tiles)}
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)

    def save():
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)

    net, run, fn = make_model(a.ckpt, dev)
    maps_path = os.path.join(out_dir, "tcv_maps")
    os.makedirs(maps_path, exist_ok=True)
    parts = [export_tcv(fwd(run, normalized(torch.from_numpy(tiles[s:s + 32]).to(dev)), dev, "fp32")) for s in range(0, len(tiles), 32)]
    for k in ("npd", "hv", "type"):
        np.save(os.path.join(maps_path, f"{k}.npy"), np.concatenate([p[k] for p in parts]))
    if "cost" in a.sections:
        res["cost"] = cost(net, tiles, dev, a.bs)
        save()
        print("cost", json.dumps(res["cost"]), flush=True)
    if "speed" in a.sections:
        res["speed"] = {}
        for bs in (1, a.bs):
            try:
                res["speed"][f"compiled_b{bs}"] = speed(fn, tiles, dev, bs, run_prec(dev), a.warmup, a.iters)
            except Exception as e:
                res["speed"][f"compiled_b{bs}"] = {"error": str(e)[:300]}
        print("speed", json.dumps({p: (v["network_ms_per_tile"]["median"] if "network_ms_per_tile" in v else v) for p, v in res["speed"].items()}), flush=True)
        save()
    if "budget" in a.sections and dev.type != "cpu":
        res["budget"] = {}
        for w in sorted(set(a.workers)):
            res["budget"][f"w{w}"] = budget(fn, tiles, w, a, dev, maps_path, a.budget_batches)
            print("budget", w, json.dumps(res["budget"][f"w{w}"]), flush=True)
            save()
    if "wsi" in a.sections and a.slide:
        res["wsi"] = wsi(fn, a, dev)
        print("wsi", json.dumps(res["wsi"]), flush=True)
    save()


if __name__ == "__main__":
    main()

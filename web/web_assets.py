import argparse
import base64
import io
import struct
import subprocess
import time
import glob
import hashlib
import json
import os
import urllib.request

import numpy as np
import torch

from tinycellvim import data, hover, metrics
from tinycellvim.model import build

N = 256 * 256
SEED, SETS, PER_SET = 0, 5, 128
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = {"he": "pannuke_tinyvims_seglinks_full"}


def model_of(ckpt):
    torch.manual_seed(0)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = build({"model": {"encoder": "tinyvim_s", "links": "seg", "num_types": sd["decoder.nc_head.head.weight"].shape[0]}, "weights": None})
    m.load_state_dict(sd)
    return m.eval()


def weights_of(ckpt, **settings):
    m = model_of(ckpt)
    sd = m.state_dict()
    tensors, chunks, off = {}, [], 0
    for k, v in sd.items():
        x = v.detach().float().contiguous().numpy().ravel()
        tensors[k] = {"off": off, "shape": list(v.shape)}
        chunks.append(x)
        off += x.size
    d = m.decoder
    meta = {"floats": off, "tensors": tensors, "config": {"tile": 256, "width": d.paths["np"]["bottleneck"].conv1.out_channels,
                                                         "num_types": m.cfg.num_types, "link_to": list(d.link_to), **settings}}
    print(f"{len(tensors)} tensors, {off / 1e6:.3f} M floats, config {meta['config']}")
    return np.concatenate(chunks).astype("<f4"), meta


def export_weights(ckpt, out, **settings):
    w, meta = weights_of(ckpt, **settings)
    w.tofile(os.path.join(out, "tcv.f32"))
    with open(os.path.join(out, "tcv.json"), "w") as f:
        json.dump(meta, f)


def page_file(path, name, content):
    with open(path, "w") as f:
        f.write(f"TCV_FILE({json.dumps(name)}, {json.dumps(content)});\n")
    print(f"{path}: {os.path.getsize(path) / 1e6:.1f} MB")


def checkpoint(run, folder, split=1):
    info = json.load(open(os.path.join(ROOT, "results", run, f"split{split}", "checkpoint.json")))
    path = os.path.join(folder, f"{run}_split{split}.pt")
    if not os.path.exists(path):
        if not info.get("download"):
            raise SystemExit(f"{path} is missing, and results/{run}/split{split}/checkpoint.json has no link to download it from")
        os.makedirs(folder, exist_ok=True)
        print(f"downloading {run}, split {split} ({info['bytes'] / 1e6:.1f} MB)")
        urllib.request.urlretrieve(info["download"], path + ".part")
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != info["sha256"]:
            raise SystemExit(f"{path}: not the checkpoint of results/{run}/split{split} (sha256 differs)")
    return path


def models(a):
    for name, run in APP.items():
        res = json.load(open(os.path.join(ROOT, "results", run, "split1", "result.json")))
        settings = {"run": run, "split": 1, "post": res["val"]["post"]}
        w, meta = weights_of(checkpoint(run, a.weights), **settings)
        os.makedirs(a.out, exist_ok=True)
        page_file(os.path.join(a.out, name + ".js"), "models/" + name, {"manifest": meta, "weights": base64.b64encode(w.tobytes()).decode()})


def examples(a):
    for p in sorted(glob.glob(os.path.join(a.dir, "*.jpg")) + glob.glob(os.path.join(a.dir, "*.png"))):
        stem, ext = os.path.splitext(os.path.basename(p))
        with open(p, "rb") as f:
            raw = f.read()
        page_file(os.path.join(a.dir, stem + ".js"), "examples/" + stem,
                  {"name": os.path.basename(p), "type": "image/png" if ext == ".png" else "image/jpeg", "data": base64.b64encode(raw).decode()})


def slide_reader(src):
    if not src.startswith("http"):
        f = open(src, "rb")

        def rd(a, n):
            f.seek(a)
            return f.read(n)
        return rd

    def rd(a, n):
        for k in range(5):
            out = subprocess.run(["curl", "-s", "-L", "--max-time", "120", "-r", f"{a}-{a + n - 1}", src], capture_output=True).stdout
            if len(out) == n:
                return out
            time.sleep(1.5 * (k + 1))
        raise IOError(f"{src}: asked {n} bytes at {a}, got {len(out)}")
    return rd


def tiff_pages(rd):
    h = rd(0, 16)
    E = "<" if h[:2] == b"II" else ">"
    big = struct.unpack(E + "H", h[2:4])[0] == 43
    nb, es, pw, P = (8, 20, 8, "Q") if big else (2, 12, 4, "I")
    at = struct.unpack(E + P, h[8:16] if big else h[4:8])[0]
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 16: 8}
    while at:
        n = struct.unpack(E + ("Q" if big else "H"), rd(at, nb))[0]
        body = rd(at + nb, n * es + pw)
        tags = {}
        for i in range(n):
            o = i * es
            tag, typ = struct.unpack(E + "HH", body[o:o + 4])
            tags[tag] = (typ, struct.unpack(E + P, body[o + 4:o + 4 + pw])[0], body[o + es - pw:o + es])

        def val(t, tags=tags):
            typ, cnt, inl = tags[t]
            n = size.get(typ, 1) * cnt
            b = inl[:n] if n <= pw else rd(struct.unpack(E + P, inl)[0], n)
            return b if typ in (1, 2, 7) else list(struct.unpack(E + {3: "H", 4: "I", 16: "Q"}[typ] * cnt, b))
        yield tags, val
        at = struct.unpack(E + P, body[n * es:n * es + pw])[0]


def slide_thumb(src, width=480):
    from PIL import Image
    adobe = bytes([0xFF, 0xEE, 0, 14, 0x41, 0x64, 0x6F, 0x62, 0x65, 0, 100, 0, 0, 0, 0, 0])
    rd = slide_reader(src)
    for tags, val in tiff_pages(rd):
        if 322 in tags or 273 not in tags or val(259)[0] != 7:
            continue
        w, h, rows = val(256)[0], val(257)[0], val(278)[0]
        tables = val(347) if 347 in tags else b""
        tables = tables[2:-2] if tables[-2:] == b"\xff\xd9" else tables[2:]
        rgb = val(262)[0] == 2
        offs, cnts = val(273), val(279)
        a = min(offs)
        blob = rd(a, max(o + c for o, c in zip(offs, cnts)) - a)
        out = np.full((h, w, 3), 255, np.uint8)
        for i, (o, c) in enumerate(zip(offs, cnts)):
            st = blob[o - a:o - a + c]
            part = np.asarray(Image.open(io.BytesIO(st[:2] + (adobe if rgb else b"") + tables + st[2:])).convert("RGB"))[:min(rows, h - i * rows)]
            out[i * rows:i * rows + len(part)] = part
        return Image.fromarray(out).resize((width, max(1, round(h * width / w))), Image.LANCZOS)
    raise SystemExit(f"{src}: no thumbnail in JPEG strips")


def thumb(a):
    im = slide_thumb(a.slide, a.width)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    im.save(a.out, quality=86)
    print(a.out, im.size)


def export_tiles(root, split, out):
    fold = data.load_fold(root, data.SPLITS[split][2])
    idx = np.sort(np.random.default_rng(SEED).choice(len(fold["img"]), SETS * PER_SET, replace=False).reshape(SETS, PER_SET), 1).ravel()
    np.stack([np.asarray(fold["img"][j]) for j in idx]).astype(np.uint8).tofile(os.path.join(out, "tiles.u8"))
    np.savez_compressed(os.path.join(out, "gt.npz"), inst=np.stack([np.asarray(fold["inst"][j]) for j in idx]),
                        type=np.stack([np.asarray(fold["type"][j]) for j in idx]), tissue=np.asarray(fold["tissue"])[idx])
    print(f"{len(idx)} tiles of fold {data.SPLITS[split][2]}")


def export(a):
    os.makedirs(a.out, exist_ok=True)
    export_weights(a.ckpt, a.out)
    export_tiles(a.data, a.split, a.out)


def browser_maps(d, n):
    npd, hv, typ = np.zeros((n, 256, 256), np.float32), np.zeros((n, 2, 256, 256), np.float32), np.zeros((n, 256, 256), np.uint8)
    for p in glob.glob(os.path.join(d, "maps_*.bin")):
        t0 = int(os.path.basename(p)[5:-4])
        raw = np.fromfile(p, np.uint8)
        per = N * 4 * 3 + N
        for b in range(len(raw) // per):
            r = raw[b * per:(b + 1) * per]
            npd[t0 + b] = r[:N * 4].view(np.float32).reshape(256, 256)
            hv[t0 + b] = r[N * 4:N * 12].view(np.float32).reshape(2, 256, 256)
            typ[t0 + b] = r[N * 12:].reshape(256, 256)
    return npd, hv, typ


def score(a):
    m = model_of(a.ckpt)
    tiles = np.fromfile(os.path.join(a.assets, "tiles.u8"), np.uint8).reshape(-1, 256, 256, 3)
    gt = np.load(os.path.join(a.assets, "gt.npz"))
    n = len(tiles) if not a.n else a.n
    post = tuple(float(x) if i < 2 else int(x) for i, x in enumerate(a.post.split(",")))
    bn, bh, bt = browser_maps(a.maps, n)
    rows = {"pytorch": [], "browser": []}
    same, dmax = 0, {"npd": 0.0, "hv": 0.0}
    with torch.no_grad():
        for s in range(0, n, 16):
            o = m.export(m(data.inputs(tiles[s:s + 16], "cpu")))
            for b in range(len(o["npd"])):
                j = s + b
                ref = {"npd": o["npd"][b], "hv": o["hv"][b], "type": o["type"][b]}
                web = {"npd": bn[j], "hv": bh[j], "type": bt[j]}
                dmax["npd"] = max(dmax["npd"], float(np.abs(ref["npd"] - web["npd"]).max()))
                dmax["hv"] = max(dmax["hv"], float(np.abs(ref["hv"] - web["hv"]).max()))
                outs = {}
                for name, o_ in (("pytorch", ref), ("browser", web)):
                    inst, types = hover.readout(o_, post)
                    outs[name] = inst
                    rows[name].append(metrics.score_image(gt["inst"][j], gt["type"][j], inst, types))
                same += int(((outs["pytorch"] > 0) == (outs["browser"] > 0)).sum())
    res = {"tiles": n, "post": post, "max_abs_diff": dmax, "foreground_pixels_identical": same / (n * N)}
    for name, r in rows.items():
        s = metrics.summarize(r, np.asarray(gt["tissue"][:n]))
        res[name] = {k: round(s[k], 4) for k in ("bPQ", "mPQ", "F1")}
    print(json.dumps(res, indent=1))
    if a.save:
        with open(a.save, "w") as f:
            json.dump(res, f, indent=1)


def compare(a):
    m = model_of(a.ckpt)
    tiles = np.fromfile(os.path.join(a.assets, "tiles.u8"), np.uint8).reshape(-1, 256, 256, 3)[:a.n]
    with torch.no_grad():
        o = m.export(m(data.inputs(tiles, "cpu")))
    bn, bh, bt = browser_maps(a.maps, a.n)
    print("npd max|d|", np.abs(o["npd"] - bn).max(), "mean|d|", np.abs(o["npd"] - bn).mean(), "ref range", o["npd"].min(), o["npd"].max())
    print("hv  max|d|", np.abs(o["hv"] - bh).max(), "mean|d|", np.abs(o["hv"] - bh).mean())
    print("fg agree", ((o["npd"] > 0) == (bn > 0)).mean(), "type agree", (o["type"] == bt).mean())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--data", default="data")
    e.add_argument("--split", type=int, choices=sorted(data.SPLITS), default=1)
    e.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--assets", required=True)
    s.add_argument("--maps", required=True)
    s.add_argument("--post", default="0.5,0.5,20")
    s.add_argument("--n", type=int, default=0)
    s.add_argument("--save")
    c = sub.add_parser("compare")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--assets", required=True)
    c.add_argument("--maps", required=True)
    c.add_argument("--n", type=int, required=True)
    g = sub.add_parser("models")
    g.add_argument("--weights", default=os.path.join(ROOT, "weights"))
    g.add_argument("--out", default=os.path.join(ROOT, "web", "models"))
    x = sub.add_parser("examples")
    x.add_argument("--dir", default=os.path.join(ROOT, "web", "examples"))
    t = sub.add_parser("thumb")
    t.add_argument("slide")
    t.add_argument("out")
    t.add_argument("--width", type=int, default=480)
    a = ap.parse_args()
    {"export": export, "score": score, "compare": compare, "models": models, "examples": examples, "thumb": thumb}[a.cmd](a)


if __name__ == "__main__":
    main()

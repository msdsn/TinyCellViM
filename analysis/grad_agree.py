import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from tinycellvim.model import build
from tinycellvim import data, hover
from tinycellvim.hover import PATHS, focal_tversky_np, msge, hv_maps
from tinycellvim.nn import dice, xentropy, focal_tversky
torch.set_num_threads(os.cpu_count())
ASSETS = os.environ.get("ASSETS", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "runs", "assets"))
tiles = np.fromfile(os.path.join(ASSETS, "tiles.u8"), np.uint8).reshape(-1, 256, 256, 3)
gt = np.load(os.path.join(ASSETS, "gt.npz"))


def losses(out, inst, typ, nt):
    np_p, nc_p, hv = out["np"].float().softmax(1), out["nc"].float().softmax(1), out["hv"].float()
    np_t = F.one_hot((inst > 0).long(), 2).permute(0, 3, 1, 2).float()
    nc_t = F.one_hot(typ.long(), nt).permute(0, 3, 1, 2).float()
    hv_t = hv_maps(inst)
    l_np = focal_tversky_np(np_p, np_t) + dice(np_p, np_t)
    d = hv - hv_t
    l_hv = 2.5 * (d * d).mean() + 8.0 * msge(hv, hv_t, np_t)
    l_nc = 0.5 * xentropy(nc_p, nc_t) + 0.2 * dice(nc_p, nc_t) + 0.5 * focal_tversky(nc_p, nc_t)
    return {"np": l_np, "hv": l_hv, "nc": l_nc}


def run(ckpt, links, idx):
    torch.manual_seed(0)
    m = build({"model": {"encoder": "tinyvim_s", "links": links}, "weights": None})
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    m.eval()
    dec = m.decoder
    res = {}
    for j in idx:
        x = data.inputs(tiles[j:j + 1], "cpu")
        inst = torch.from_numpy(gt["inst"][j:j + 1].astype(np.int64))
        typ = torch.from_numpy(gt["type"][j:j + 1].astype(np.int64))
        if inst.max() == 0:
            continue
        s0, s1, s2, s3 = m.encoder(x)
        p0, p1, p2 = [mm(f) for mm, f in zip(dec.skip_projs, (s0, s1, s2))]
        a = {}
        for k in PATHS:
            path = dec.paths[k]
            d = path["bottleneck"](s3); d = path["up3"](d, skip=p2); d = path["up2"](d, skip=p1)
            a[k] = path["up1"](d, skip=p0)
        mid = {k: v for k, v in a.items()}
        a = dec.link(dec.link_mid, a)
        f = {k: dec.paths[k]["refine"](dec.paths[k]["up_hr2"](dec.paths[k]["up_hr1"](a[k]))) for k in PATHS}
        full = {k: v for k, v in f.items()}
        f = dec.link(dec.link_out, f)
        out = {"np": dec.np_head(f["np"]), "hv": dec.hv_head(f["hv"]), "nc": dec.nc_head(f["nc"])}
        L = losses(out, inst, typ, m.cfg.num_types)
        for pt, feats, links_ in (("stride4", mid, dec.link_mid), ("full", full, dec.link_out)):
            g = {(lk, src): torch.autograd.grad(L[lk], feats[src], retain_graph=True, allow_unused=True)[0]
                 for lk in PATHS for src in PATHS}
            for key in links_.keys():
                src, dst = key.split("2")
                own, cross = g[(src, src)], g[(dst, src)]
                if own is None or cross is None:
                    continue
                c = F.cosine_similarity(own.flatten(), cross.flatten(), dim=0).item()
                r = (cross.norm() / own.norm().clamp_min(1e-12)).item()
                res.setdefault((pt, key), []).append((c, r))
    return res


if __name__ == "__main__":
    ckpt, links = sys.argv[1], sys.argv[2]
    res = run(ckpt, links, list(range(0, 640, 4)))
    for (pt, key), v in sorted(res.items()):
        v = np.array(v)
        print(f"{pt:8s} {key:6s} median cos {np.median(v[:, 0]):+.3f}  negative {100 * (v[:, 0] < 0).mean():5.1f}%")

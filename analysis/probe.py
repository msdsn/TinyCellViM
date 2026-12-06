import os, sys
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, mean_squared_error
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from tinycellvim.model import build
from tinycellvim import data
from tinycellvim.hover import PATHS, hv_maps
torch.set_num_threads(os.cpu_count())
ASSETS = os.environ.get("ASSETS", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "runs", "assets"))
tiles = np.fromfile(os.path.join(ASSETS, "tiles.u8"), np.uint8).reshape(-1, 256, 256, 3)
gt = np.load(os.path.join(ASSETS, "gt.npz"))


def features(ckpt, links, enc="tinyvim_s", per=256, seed=0):
    torch.manual_seed(0)
    m = build({"model": {"encoder": enc, "links": links}, "weights": None})
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    m.eval()
    dec = m.decoder
    rng = np.random.default_rng(seed)
    X = {k: [] for k in PATHS}
    Y = {"fg": [], "cls": [], "hv": []}
    with torch.no_grad():
        for s in range(0, 640, 16):
            x = data.inputs(tiles[s:s + 16], "cpu")
            s0, s1, s2, s3 = m.encoder(x)
            p0, p1, p2 = [mm(f) for mm, f in zip(dec.skip_projs, (s0, s1, s2))]
            a = {}
            for k in PATHS:
                path = dec.paths[k]
                d = path["bottleneck"](s3); d = path["up3"](d, skip=p2); d = path["up2"](d, skip=p1)
                a[k] = path["up1"](d, skip=p0)
            if dec.link_to:
                a = dec.link(dec.link_mid, a)
            f = {k: dec.paths[k]["refine"](dec.paths[k]["up_hr2"](dec.paths[k]["up_hr1"](a[k]))) for k in PATHS}
            inst = torch.from_numpy(gt["inst"][s:s + 16].astype(np.int64))
            hv = hv_maps(inst).numpy()
            for b in range(len(x)):
                j = s + b
                pix = rng.choice(256 * 256, per, replace=False)
                for k in PATHS:
                    X[k].append(f[k][b].reshape(f[k].shape[1], -1).numpy()[:, pix].T)
                Y["fg"].append((gt["inst"][j].ravel()[pix] > 0).astype(int))
                Y["cls"].append(gt["type"][j].ravel()[pix].astype(int))
                Y["hv"].append(hv[b].reshape(-1, 2)[pix] if hv.shape[-1] == 2 else hv[b].reshape(2, -1).T[pix])
    return {k: np.concatenate(v) for k, v in X.items()}, {k: np.concatenate(v) for k, v in Y.items()}


def score(Xtr, Xte, ytr, yte, kind):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if kind == "reg":
        m = Ridge(alpha=1.0).fit(Xtr, ytr)
        return mean_squared_error(yte, m.predict(Xte))
    m = LogisticRegression(max_iter=300, C=1.0).fit(Xtr, ytr)
    return log_loss(yte, m.predict_proba(Xte), labels=m.classes_)


if __name__ == "__main__":
    ckpt, links = sys.argv[1], sys.argv[2]
    enc = sys.argv[3] if len(sys.argv) > 3 else "tinyvim_s"
    X, Y = features(ckpt, links, enc=enc)
    n = len(Y["fg"]) // 2
    tasks = {"np": ("fg", "clf"), "hv": ("hv", "reg"), "nc": ("cls", "clf")}
    for k, (t, kind) in tasks.items():
        base = score(X[k][:n], X[k][n:], Y[t][:n], Y[t][n:], kind)
        for j in PATHS:
            if j == k:
                continue
            both = score(np.hstack([X[k][:n], X[j][:n]]), np.hstack([X[k][n:], X[j][n:]]), Y[t][:n], Y[t][n:], kind)
            print(f"{j}->{k}: held-out loss {base:.4f} -> {both:.4f}  reduction {100 * (base - both) / base:+.2f}%", flush=True)

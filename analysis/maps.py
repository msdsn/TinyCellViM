import os, sys, time
import numpy as np
import torch
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
from tinycellvim.model import build
from tinycellvim import data, hover
torch.set_num_threads(os.cpu_count())
ASSETS = os.environ.get("ASSETS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "assets")))
OUT = os.environ.get("MAPS", os.path.join(REPO, "runs", "maps"))
os.makedirs(OUT, exist_ok=True)
RUNS = {"none": (os.environ.get("CKPT_NONE", "runs/weights/pannuke_tinyvims_nolinks_split1.pt"), (0.3, 0.5, 20)),
        "seg": (os.environ.get("CKPT_SEG", "runs/weights/pannuke_tinyvims_seglinks_split1.pt"), (0.5, 0.5, 20)),
        "full": (os.environ.get("CKPT_FULL", "runs/weights/pannuke_tinyvims_fulllinks_split1.pt"), (0.3, 0.5, 20))}
tiles = np.fromfile(os.path.join(ASSETS, "tiles.u8"), np.uint8).reshape(-1, 256, 256, 3)
n = len(tiles)
for name in sys.argv[1:]:
    ckpt, post = RUNS[name]
    torch.manual_seed(0)
    m = build({"model": {"encoder": "tinyvim_s", "links": name}, "weights": None})
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    m.eval()
    npd = np.zeros((n, 256, 256), np.float16); hv = np.zeros((n, 2, 256, 256), np.float16)
    typ = np.zeros((n, 256, 256), np.uint8); nc = np.zeros((n, 5, 256, 256), np.float16)
    inst = np.zeros((n, 256, 256), np.int32); types = []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, 16):
            o = m.export(m(data.inputs(tiles[s:s + 16], "cpu")))
            for b in range(len(o["npd"])):
                j = s + b
                ob = {"npd": o["npd"][b], "hv": o["hv"][b], "type": o["type"][b]}
                npd[j], hv[j], typ[j], nc[j] = o["npd"][b], o["hv"][b], o["type"][b], o["nc_fg"][b]
                ins, ty = hover.readout(ob, post)
                inst[j] = ins
                types.append(np.array(sorted(ty.items()), np.int32).reshape(-1, 2))
            print(name, s + 16, f"{time.time() - t0:.0f}s", flush=True)
    tlist = np.concatenate([np.column_stack([np.full(len(t), j, np.int32), t]) for j, t in enumerate(types) if len(t)])
    np.savez_compressed(os.path.join(OUT, f"{name}.npz"), npd=npd, hv=hv, type=typ, nc=nc, inst=inst, types=tlist)
    print(name, "saved", flush=True)

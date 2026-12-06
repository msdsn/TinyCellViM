import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grad_agree as G

CK = os.environ.get("CKPTS", "runs/weights")
ENC = {"tinyvims": "tinyvim_s", "convnextv2pico": "convnextv2_pico", "resnet18": "resnet18"}


def run(enc, links, ckpt, idx):
    orig = G.build

    def b(cfg):
        cfg = dict(cfg); cfg["model"] = dict(cfg["model"], encoder=ENC[enc])
        return orig(cfg)
    G.build = b
    try:
        return G.run(ckpt, links, idx)
    finally:
        G.build = orig


if __name__ == "__main__":
    idx = list(range(0, 640, 4))
    out = {}
    for enc in ENC:
        for sp in (1, 2):
            for l, ln in (("seglinks", "seg"), ("fulllinks", "full")):
                res = run(enc, ln, f"{CK}/pannuke_{enc}_{l}_s{sp}.pt", idx)
                for (pt, key), v in res.items():
                    v = np.array(v)
                    out[f"{enc}|{sp}|{ln}|{pt}|{key}"] = [float(np.median(v[:, 0])), float((v[:, 0] < 0).mean()), len(v)]
                print(enc, sp, ln, flush=True)
    json.dump(out, open("grad_loop.json", "w"), indent=1)

import os
import numpy as np

HERE = os.environ.get("MAPS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "maps"))
ASSETS = os.environ.get("ASSETS", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "runs", "assets"))
gt = np.load(os.path.join(ASSETS, "gt.npz"))
for name in ("none", "seg", "full"):
    z = np.load(os.path.join(HERE, f"{name}.npz"))
    inst, typ_map = z["inst"], z["type"]
    T = {(int(j), int(i)): int(t) for j, i, t in z["types"]}
    um = uv = mm = mv = 0
    fp_pix = fp_nc = 0
    for j in range(len(inst)):
        g = gt["inst"][j].astype(np.int64)
        p = inst[j].astype(np.int64)
        ng, npr = int(g.max()) + 1, int(p.max()) + 1
        c = np.bincount((g * npr + p).ravel(), minlength=ng * npr).reshape(ng, npr)
        ga, pa = c.sum(1), c.sum(0)
        inter = c[1:, 1:]
        iou = inter / (ga[1:, None] + pa[None, 1:] - inter + 1e-9) if ng > 1 and npr > 1 else np.zeros((0, max(npr - 1, 0)))
        best = iou.max(0) if iou.size else np.zeros(npr - 1)
        for q in range(1, npr):
            if pa[q] == 0:
                continue
            bg = T.get((j, q), 0) == 0
            if best[q - 1] >= 0.5:
                mm += 1; mv += bg
            else:
                um += 1; uv += bg
        fpm = (p > 0) & (g == 0)
        fp_pix += int(fpm.sum()); fp_nc += int((fpm & (typ_map[j] > 0)).sum())
    print(f"{name:5s} unmatched {um:5d} caught {100 * uv / max(um, 1):5.1f}% | matched {mm:5d} lost {100 * mv / max(mm, 1):4.1f}% | "
          f"P(NC fg | NP FP pixel) {fp_nc / max(fp_pix, 1):.3f}")

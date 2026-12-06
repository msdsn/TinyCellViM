import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RESULTS = os.path.join(ROOT, "results")
ENCODERS = (("tinyvims", "TinyViM-S"), ("convnextv2pico", "ConvNeXt V2-Pico"), ("resnet18", "ResNet-18"))
LINKS = ("nolinks", "seglinks", "fulllinks")
B, SEED = 10000, 0


def test(run, split):
    with open(os.path.join(RESULTS, run, f"split{split}", "result.json")) as f:
        return json.load(f)["test"]


def tissue_mean(v, strata):
    m = [np.nanmean(v[ix]) for ix in strata if np.isfinite(v[ix]).any()]
    return float(np.mean(m))


def resample(vectors, strata, rng):
    names = list(vectors)
    V = np.stack([vectors[n] for n in names])
    per = np.full((len(strata), len(names), B), np.nan)
    for k, ix in enumerate(strata):
        for b in range(0, B, 500):
            pick = ix[rng.integers(0, len(ix), (500, len(ix)))]
            x = V[:, pick]
            ok = np.isfinite(x)
            n = ok.sum(-1)
            per[k, :, b:b + 500] = np.where(n > 0, np.where(ok, x, 0).sum(-1) / np.maximum(n, 1), np.nan)
    return dict(zip(names, np.nanmean(per, 0)))


def interval(point, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"value": float(point), "lo": float(lo), "hi": float(hi), "share_not_above_0": float((boot <= 0).mean())}


def show(r, digits=4, sign=False):
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{f.format(r['value'])} [{f.format(r['lo'])}, {f.format(r['hi'])}]"


def dataset(name, metrics, strata_of, fold_of, check):
    by_fold, points = {}, {}
    for enc, _ in ENCODERS:
        for links in LINKS:
            for s in (1, 2, 3):
                t = test(f"{name}_{enc}_{links}", s)
                fold = fold_of(t)
                for m in metrics:
                    v = np.array(t[f"per_image_{m}"], np.float64)
                    by_fold.setdefault(fold, {})[(enc, links, s, m)] = v
                    points[(enc, links, s, m)] = tissue_mean(v, strata_of(fold))
                    assert abs(points[(enc, links, s, m)] - t[m]) < 1e-9, (name, enc, links, s, m, points[(enc, links, s, m)], t[m])
    boots = {}
    for i, fold in enumerate(sorted(by_fold, key=str)):
        boots.update(resample(by_fold[fold], strata_of(fold), np.random.default_rng([SEED, check, i])))
    return points, boots


def report(name, metrics, points, boots, out):
    mean3 = lambda d, enc, links, m: sum(d[(enc, links, s, m)] for s in (1, 2, 3)) / 3
    print(f"\n== {name}: TinyCellViM (TinyViM-S, seg links), test folds, 95% interval over the test images")
    for m in metrics:
        row = {f"split{s}": interval(points[("tinyvims", "seglinks", s, m)], boots[("tinyvims", "seglinks", s, m)]) for s in (1, 2, 3)}
        row["mean"] = interval(mean3(points, "tinyvims", "seglinks", m), mean3(boots, "tinyvims", "seglinks", m))
        out[f"{name}.{m}"] = row
        print(f"  {m}: mean of the three splits {show(row['mean'])};  " + ";  ".join(f"split {s} {show(row[f'split{s}'])}" for s in (1, 2, 3)))
    for a, b, title in (("seglinks", "nolinks", "seg links against no links"), ("seglinks", "fulllinks", "seg links against full links")):
        print(f"\n== {name}: {title} (difference on the same test images)")
        for m in metrics:
            apart = 0
            for enc, label in ENCODERS:
                d = {s: interval(points[(enc, a, s, m)] - points[(enc, b, s, m)], boots[(enc, a, s, m)] - boots[(enc, b, s, m)]) for s in (1, 2, 3)}
                mean = interval(mean3(points, enc, a, m) - mean3(points, enc, b, m), mean3(boots, enc, a, m) - mean3(boots, enc, b, m))
                apart += sum(r["lo"] > 0 or r["hi"] < 0 for r in d.values())
                out[f"{name}.{m}.{a}-{b}.{enc}"] = {"mean": mean, **{f"split{s}": d[s] for s in d}}
                print(f"  {m:4s} {label:17s} mean {show(mean, sign=True)};  " + ";  ".join(f"split {s} {show(d[s], sign=True)}" for s in d))
            every = interval(np.mean([mean3(points, e, a, m) - mean3(points, e, b, m) for e, _ in ENCODERS]),
                             np.mean([mean3(boots, e, a, m) - mean3(boots, e, b, m) for e, _ in ENCODERS], 0))
            out[f"{name}.{m}.{a}-{b}.all"] = {"mean": every, "intervals_without_0": apart}
            print(f"  {m:4s} {'all three encoders':17s} mean {show(every, sign=True)};  the interval leaves out 0 in {apart} of the 9 comparisons")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pannuke", required=True, help="folder with fold0, fold1, fold2 of the PanNuke cache (tissue.npy in each)")
    a = ap.parse_args()
    out = {"resamples": B, "seed": SEED, "level": 0.95}

    tissue = {f: np.load(os.path.join(a.pannuke, f"fold{f}", "tissue.npy")) for f in (0, 1, 2)}
    strata = {f: [np.flatnonzero(t == k) for k in np.unique(t)] for f, t in tissue.items()}
    points, boots = dataset("pannuke", ("bPQ", "mPQ"), lambda f: strata[f], lambda t: t["fold"], 1)
    report("pannuke", ("bPQ", "mPQ"), points, boots, out)

    sizes = {}
    def whole(fold):
        return [np.arange(sizes[fold])]
    for s in (1, 2, 3):
        t = test("lizard_tinyvims_seglinks", s)
        sizes[t["fold"]] = len(t["per_image_bPQ"])
    points, boots = dataset("lizard", ("bPQ",), whole, lambda t: t["fold"], 2)
    report("lizard", ("bPQ",), points, boots, out)

    t = test("deepliif_tinyvims_seglinks", 1)
    v = np.array(t["per_image_Dice"], np.float64)
    assert abs(v.mean() - t["Dice"]) < 1e-9
    r = interval(v.mean(), resample({"dice": v}, [np.arange(len(v))], np.random.default_rng([SEED, 3]))["dice"])
    out["deepliif.Dice"] = r
    print(f"\n== deepliif: Dice of the {len(v)} test images {show(r, 2)}")

    os.makedirs(os.path.join(ROOT, "runs", "ci"), exist_ok=True)
    with open(os.path.join(ROOT, "runs", "ci", "ci.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nwritten runs/ci/ci.json")

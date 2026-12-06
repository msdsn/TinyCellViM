import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(HERE, "out")
SEEDS, SPLITS, METRICS = (0, 1, 2), (1, 2, 3), ("bPQ", "mPQ")
LINKS = (("nolinks", "none"), ("seglinks", "seg"))


def test(folder, split):
    path = os.path.join(folder, f"split{split}", "result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["test"]


def run(links, seed):
    name = f"pannuke_tinyvims_{links}" + (f"_seed{seed}" if seed else "")
    return {s: test(os.path.join(RESULTS, name), s) for s in SPLITS}


def table():
    v = {}
    for links, _ in LINKS:
        for seed in SEEDS:
            r = run(links, seed)
            for m in METRICS:
                x = [r[s][m] if r[s] else None for s in SPLITS]
                v[(links, seed, m)] = x + [sum(x) / 3 if None not in x else None]
    return v


def over_seeds(v, links, m, j):
    x = [v[(links, seed, m)][j] for seed in SEEDS]
    return (sum(x) / len(x), st.stdev(x)) if None not in x else None


def tex(v):
    num = lambda x: "pending" if x is None else f"{x:.4f}"
    pm = lambda x: "pending" if x is None else f"{x[0]:.4f}\\,$\\pm$\\,{x[1]:.4f}"
    rows = []
    for links, label in LINKS:
        for seed in SEEDS:
            rows.append(f"{label if seed == SEEDS[0] else ''} & {seed} & " + " & ".join(num(v[(links, seed, m)][j]) for m in METRICS for j in range(4)) + " \\\\")
        rows.append(" & mean\\,$\\pm$\\,SD & " + " & ".join(pm(over_seeds(v, links, m, j)) for m in METRICS for j in range(4)) + " \\\\")
        rows.append("\\midrule")
    cells = []
    for m in METRICS:
        for j in range(4):
            a, b = over_seeds(v, "seglinks", m, j), over_seeds(v, "nolinks", m, j)
            cells.append("pending" if a is None or b is None else f"{a[0] - b[0]:+.4f}".replace("-", "$-$"))
    rows.append("seg $-$ none & means & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows) + "\n"


PARTS = (("nolinks", "none", (1, 2, 3)), ("seglinks", "seg", (1, 2, 3)),
         ("seglinks_nohv2np", "seg without HV$\\to$NP", (1, 2, 3)),
         ("seglinks_nonc", "seg without NC$\\to$NP and NC$\\to$HV", (1, 2, 3)),
         ("seglinks_nonc2np", "seg without NC$\\to$NP", (1, 2, 3)),
         ("seglinks_sgnc", "seg, no gradient into the NC path", (1, 2, 3)))


def parts_tex():
    seg = run("seglinks", 0)
    rows = []
    for name, label, splits in PARTS:
        r = {s: test(os.path.join(RESULTS, f"pannuke_tinyvims_{name}"), s) for s in splits}
        cells = [f"{r[s]['bPQ']:.4f} / {r[s]['mPQ']:.4f}" if s in r else "--" for s in SPLITS]
        mean = lambda f: sum(f(s) for s in splits) / len(splits)
        cells.append(f"{mean(lambda s: r[s]['bPQ']):.4f} / {mean(lambda s: r[s]['mPQ']):.4f}")
        if name == "seglinks":
            cells.append("")
        else:
            cells.append(f"{mean(lambda s: r[s]['bPQ'] - seg[s]['bPQ']):+.4f} / {mean(lambda s: r[s]['mPQ'] - seg[s]['mPQ']):+.4f}".replace("-", "$-$"))
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
        if name == "seglinks":
            rows.append("\\midrule")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    v = table()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "seeds.tex"), "w") as f:
        f.write(tex(v))
    print(tex(v))
    with open(os.path.join(OUT, "link_parts.tex"), "w") as f:
        f.write(parts_tex())
    print(parts_tex())

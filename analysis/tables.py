import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "out")
ENC = [("tinyvims", "TinyViM-S"), ("convnextv2pico", "ConvNeXt V2-Pico"), ("resnet18", "ResNet-18")]
LINKS = [("nolinks", "none"), ("seglinks", "seg"), ("fulllinks", "full")]
DATA = [("pannuke", "mPQ"), ("lizard", "mPQ+")]


def runs(run, n=3):
    out = []
    for s in range(1, n + 1):
        with open(os.path.join(RESULTS, run, f"split{s}", "result.json")) as f:
            out.append(json.load(f))
    return out


def mean(v):
    return sum(v) / len(v)


def main():
    os.makedirs(OUT, exist_ok=True)
    R = {(ds, e, l): runs(f"{ds}_{e}_{l}") for ds, _ in DATA for e, _ in ENC for l, _ in LINKS}

    def val(ds, e, l, key):
        return [r["test"][key] for r in R[(ds, e, l)]]

    rows = []
    for e, en in ENC:
        for i, (l, ln) in enumerate(LINKS):
            p = R[("pannuke", e, l)][0]["params_M"]
            cells = [f"{p['encoder'] + p['decoder']:.2f}"]
            for ds, mk in DATA:
                for key in ("bPQ", mk):
                    m = mean(val(ds, e, l, key))
                    if l == "nolinks":
                        cells.append(f"{m:.4f}")
                    else:
                        d = m - mean(val(ds, e, "nolinks", key))
                        cells.append(f"{m:.4f}\\,{{\\tiny({d:+.4f})}}".replace("(-", "($-$"))
            line = f"{en if i == 1 else ''} & {ln} & " + " & ".join(cells) + " \\\\"
            if e == "tinyvims" and l == "seglinks":
                line = "\\rowcolor[gray]{0.92}" + line
            rows.append(line)
        rows.append("\\midrule")
    with open(os.path.join(OUT, "links.tex"), "w") as f:
        f.write("\n".join(rows[:-1]) + "\n")

    for ds, mk in DATA:
        lines = []
        for e, en in ENC:
            for l, ln in LINKS:
                b, m = val(ds, e, l, "bPQ"), val(ds, e, l, mk)
                s = " & ".join(f"{x:.4f} / {y:.4f}" for x, y in zip(b, m))
                lines.append(f"{en} & {ln} & {s} & {mean(b):.4f}\\,$\\pm$\\,{st.stdev(b):.4f} / "
                             f"{mean(m):.4f}\\,$\\pm$\\,{st.stdev(m):.4f} \\\\")
            lines.append("\\midrule")
        with open(os.path.join(OUT, f"split_{ds}.tex"), "w") as f:
            f.write("\n".join(lines[:-1]) + "\n")


if __name__ == "__main__":
    main()

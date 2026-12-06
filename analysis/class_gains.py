import json
import os

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
ENC = [("tinyvims", "TinyViM-S"), ("convnextv2pico", "ConvNeXt V2-Pico"), ("resnet18", "ResNet-18")]
KEYS = {"pannuke": ["F1_Neoplastic", "F1_Inflammatory", "F1_Connective", "F1_Dead", "F1_Epithelial"],
        "lizard": ["PQ+_Neutrophil", "PQ+_Epithelial", "PQ+_Lymphocyte", "PQ+_Plasma", "PQ+_Eosinophil", "PQ+_Connective"]}


def mean(run, key):
    return sum(json.load(open(os.path.join(RES, run, f"split{s}", "result.json")))["test"][key] for s in (1, 2, 3)) / 3


for ds, keys in KEYS.items():
    print(ds, " ".join(k.split("_", 1)[1] for k in keys))
    for e, en in ENC:
        g = [mean(f"{ds}_{e}_seglinks", k) - mean(f"{ds}_{e}_nolinks", k) for k in keys]
        print(f"  {en:17s} " + " ".join(f"{x:+.3f}" for x in g))

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch._dynamo

from evaluate import device, environment, run, splits
from tinycellvim import data
from tinycellvim import hover as hover_mod
from tinycellvim.model import Config, build

DEFAULTS = {"seed": 0, "epochs": 80, "bs": 16, "lr": 3e-4, "weight_decay": 1e-4, "betas": [0.85, 0.95], "schedule": "cosine",
            "warmup": 50, "min_lr_frac": 0.01, "gamma": 0.85, "freeze_epochs": 0, "sampling": "uniform", "sampling_gamma": 0.85,
            "weights": "weights", "dataset": "pannuke", "splits": None, "stride": None, "infer_stride": None, "iters_per_epoch": None,
            "dump_maps": True, "dump_raw": False, "disk": 21, "aug": "standard", "post": None, "init": None, "model": {}}


def schedule(cfg, iters, ipe):
    warm, mn = cfg["warmup"], cfg["min_lr_frac"]

    def cosine(it):
        if it < warm:
            return (it + 1) / warm
        p = (it - warm) / (iters - warm)
        return mn + (1 - mn) * 0.5 * (1 + math.cos(math.pi * p))

    def exp(it):
        return cfg["gamma"] ** (it // ipe)

    return {"cosine": cosine, "exp": exp}[cfg["schedule"]]


def freeze(backbone, frozen):
    backbone.train(not frozen)
    backbone.requires_grad_(not frozen)


def peak_mem(dev):
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0


def train(model, cfg, fold, out, dev, ckpt_epochs):
    ipe = cfg["iters_per_epoch"] or math.ceil(data.size(fold) / cfg["bs"])
    iters, frozen = cfg["epochs"] * ipe, cfg["freeze_epochs"] * ipe
    p = None if cfg["sampling"] == "uniform" else data.cell_tissue_weights(fold, cfg["sampling_gamma"], cfg["sampling"], model.cfg.num_types)
    fold = data.to_device(fold, dev)
    gen = np.random.default_rng(cfg["seed"] + 1000)
    tgen = torch.Generator(dev).manual_seed(cfg["seed"] + 2000)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule(cfg, iters, ipe))
    path = os.path.join(out, "resume.pt")
    log = {"it": 0, "iters": iters, "iters_per_epoch": ipe, "train_s": 0.0, "nonfinite": 0, "peak_mem_GB": 0.0, "epochs": []}
    if os.path.exists(path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gen.bit_generator.state = st["gen"]
        tgen.set_state(st["tgen"])
        log = st["log"]
        print(f"[train] resumed at it {log['it']}", flush=True)
    fwd = model if dev.type != "cuda" else torch.nn.Sequential(torch.compile(model.encoder), torch.compile(model.decoder))
    model.train()
    freeze(model.encoder, log["it"] < frozen)
    t0 = time.time() - log["train_s"]
    acc, n = {}, 0
    for it in range(log["it"], iters):
        if it == frozen:
            freeze(model.encoder, False)
            torch._dynamo.reset()
        x, batch = data.train_batch(fold, gen, tgen, cfg["bs"], p, cfg["aug"])
        batch.update(model.targets(batch))
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            pred = fwd(x)
        loss, logs = model.loss(pred, batch, it)
        if torch.isfinite(loss):
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            for k, v in {"loss": loss.detach(), **logs}.items():
                acc[k] = acc.get(k, 0.0) + float(v)
            n += 1
        else:
            log["nonfinite"] += 1
            if log["nonfinite"] > 20:
                raise FloatingPointError(f"non-finite loss {log['nonfinite']} times (last at it {it})")
        sched.step()
        if (it + 1) % ipe == 0:
            epoch = (it + 1) // ipe
            log.update(it=it + 1, train_s=time.time() - t0, peak_mem_GB=max(log["peak_mem_GB"], peak_mem(dev)))
            log["epochs"].append({"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_s": round(log["train_s"], 1),
                                  **{k: v / n for k, v in acc.items()}})
            print(f"[train] epoch {epoch}/{cfg['epochs']} it {it + 1}/{iters} " + " ".join(f"{k} {v / n:.4f}" for k, v in acc.items())
                  + f" | {(it + 1) / log['train_s']:.2f} it/s", flush=True)
            acc, n = {}, 0
            if epoch % ckpt_epochs == 0 or epoch == cfg["epochs"]:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.bit_generator.state,
                            "tgen": tgen.get_state(), "log": log}, path + ".tmp")
                os.replace(path + ".tmp", path)
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ckpt_epochs", type=int, default=5)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = {**DEFAULTS, **json.load(f)}
    if a.split not in splits(cfg):
        ap.error(f"split {a.split} not in {sorted(splits(cfg))}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    data.DISK = cfg["disk"] / 2
    dev = device()
    torch._dynamo.config.suppress_errors = True
    hover_mod.NT_TUNE = Config(**cfg["model"]).num_types
    torch.manual_seed(cfg["seed"])
    model = build(cfg)
    if cfg["init"]:
        model.load_state_dict(torch.load(cfg["init"], map_location="cpu", weights_only=True))
    model = model.to(dev)
    tile = model.cfg.tile
    ts = data.train_set(a.data, splits(cfg)[a.split][0], tile, cfg["stride"] or tile)
    log = train(model, cfg, ts, a.out, dev, a.ckpt_epochs)
    params = {k: round(sum(q.numel() for q in m.parameters()) / 1e6, 4) for k, m in (("encoder", model.encoder), ("decoder", model.decoder))}
    res = {"split": a.split, "config": cfg, "env": environment(dev), "params_M": params, "train": log, "it_per_s": round(log["iters"] / log["train_s"], 3),
           **run(model, cfg, a.split, a.data, a.out, dev, a.workers, model.readout, tuple(cfg["post"]) if cfg.get("post") else None)}
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(res, f)
    os.remove(os.path.join(a.out, "resume.pt"))


if __name__ == "__main__":
    main()

from dataclasses import dataclass

import torch.nn as nn

from . import encoders, hover


@dataclass(frozen=True)
class Config:
    encoder: str = "tinyvim_s"
    links: str = "none"
    link_drop: tuple = ()
    link_sg: tuple = ()
    num_types: int = 6
    num_tissues: int = 19
    tile: int = 256
    w_tissue: float = 0.1


class HoVer(nn.Module):

    def __init__(self, cfg, weights):
        super().__init__()
        self.cfg = cfg
        self.encoder, widths = encoders.build_encoder(cfg.encoder, weights)
        self.decoder = hover.Decoder(cfg, widths)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def targets(self, batch):
        return {"hv": hover.hv_maps(batch["inst"])}

    def loss(self, out, batch, it):
        return hover.loss(self.cfg, out, batch)

    def export(self, out):
        return hover.export(out)

    def readout(self, o, post):
        return hover.readout(o, post)

    def cells(self, o, inst, types):
        return hover.cells(o, inst, types)


def build(cfg):
    return HoVer(Config(**cfg["model"]), cfg["weights"])

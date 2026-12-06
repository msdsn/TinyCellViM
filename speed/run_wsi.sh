#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
exec python -u -m speed.bench_native --ckpt "${CKPT:-model.pt}" --tiles "${TILES:-runs/assets/tiles.u8}" \
  --out "${OUT:-runs/speed/wsi.json}" --sections wsi \
  --slide "${SLIDE:-slides/TCGA-GM-A2DO-01Z-00-DX1.svs}" --bs 64

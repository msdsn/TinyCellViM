# TinyCellViM

Compact cell-level analysis of H&E and IHC histopathology images.

TinyCellViM is a network of 9.3 million parameters that segments and classifies nuclei in tissue sections stained
with hematoxylin and eosin (H&E) or by immunohistochemistry (IHC). A TinyViM-S encoder feeds a decoder with three
paths, as in HoVer-Net: nuclear pixels (NP), distance maps (HV) and cell type (NC). The paths are joined by
*asymmetric links*: the two segmentation paths read the features of the classification path, but not the reverse.

This repository holds the code and the results of the paper

> E. Bozdemir, M. S. San, D. Klimstra, S. Nadeem.
> *TinyCellViM: Compact Cell-Level Analysis of H&E and IHC Histopathology Images with Local GPU Inference.*
> Manuscript under review.

The browser application of the paper, which runs the model on the GPU of the viewing computer through WebGPU, is in
its own repository, [TinyCellViM-web](https://github.com/msdsn/TinyCellViM-web).

## Results

Each benchmark has its own model with the same architecture. Scores are on the held-out data of each benchmark.

| Benchmark | Task | Score |
|---|---|---|
| PanNuke, three official splits | nuclei: segmentation and five classes | bPQ 0.684, mPQ 0.493 |
| Lizard, three folds in rotation | nuclei: segmentation and six classes | bPQ 0.594, mPQ+ 0.446 |
| MIDOG++, 111 held-out slides, seven tumor types | mitotic figures | F1 0.788 |
| Pan-tumor CD3, four tumor types (trained on one) | cells in CD3-stained tissue | AP 0.831 tumor cells, 0.772 CD3+ immune cells, 0.744 other cells |
| DeepLIIF test set | positive and negative nuclei in Ki-67 IHC | Dice 65.96, IoU 50.67 |

On one NVIDIA A100 GPU the network takes 1.43 ms per 256 x 256 tile (75 GFLOPs), and a whole slide at 40x
(24,624 tiles with tissue) takes 92 s from reading the slide to the list of nuclei.

Every number of the paper comes from a file in `results/`: one folder per run and split, with `result.json` (scores,
per-image scores, settings, software versions) and `checkpoint.json` (size, checksums and download link of the trained
model).

## What is where

| | |
|---|---|
| `tinycellvim/` | the network: `tinyvim.py` and `encoders.py` (encoders), `hover.py` (decoder, links, loss, post-processing), `model.py`; `data.py` (data and augmentation), `metrics.py` (PanNuke scores), `deploy.py` and `fastpost.py` (whole-slide speed) |
| `train.py`, `evaluate.py` | training and scoring of one split of one run |
| `configs/` | one file per run of the paper, named `<benchmark>_<encoder>_<links>` |
| `bench/` | Lizard, MIDOG++, CD3 and DeepLIIF: preparation of the data and their scores |
| `speed/` | cost and speed per tile, and the whole-slide pipeline, on one GPU; `browser_run.mjs` times the browser application |
| `analysis/` | the tables and analyses of the link study |
| `web/` | the browser application, measured: export of its weights and of test tiles (`web_assets.py`), its time per tile (`readout.html`) and its agreement with PyTorch (`serve.py`, `bench.html`) |
| `results/` | scores and checkpoints of every run |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The runs of the paper used PyTorch 2.11.0 with CUDA 13.0, NumPy 2.4.6, OpenCV 4.14.0, SciPy 1.16.3 and
scikit-image 0.25.2 on an NVIDIA RTX PRO 6000 Blackwell GPU.

Training starts from the ImageNet weights of the encoder, read from the folder `weights/`:

| Encoder | File | From |
|---|---|---|
| TinyViM-S | `tinyvim_s_1000e.pth` | [TinyViM](https://github.com/xwmaxwma/TinyViM) |
| ConvNeXt V2-Pico | `convnextv2_pico_1k_224_ema.pt` | [ConvNeXt V2](https://github.com/facebookresearch/ConvNeXt-V2) |
| ResNet-18 | downloaded by torchvision | |

## Data

All data are read from one folder (`data/` by default), which the preparation steps fill.

**PanNuke.** From the three folds in the layout `fold<k>/images/*.png`, `fold<k>/labels/*.npy` (`inst_map`,
`type_map`) and `fold<k>/types.csv`:

```bash
python -c "from tinycellvim import data; data.prepare('pannuke', 'data')"
```

**The other benchmarks.**

```bash
python -m bench.lizard <folder with images.npy, labels.npy, patch_info.csv, info.csv> data
python -m bench.midog <meta> <folder with the MIDOG++ images> data
python -m bench.cd3 <folder with the images (.tif) and annotations (.csv)> data
python -m bench.deepliif <folder with the three DeepLIIF sets> data
```

For MIDOG++, `<meta>` holds a clone of the [MIDOG++ repository](https://github.com/DeepMicroscopy/MIDOGpp) named
`repo` and the file `bench/midogpp_folds.json` of this repository (the 111 held-out slides and five folds of the
others, drawn as the MIDOG++ training script draws them).

## Training and evaluation

```bash
python train.py --config configs/pannuke_tinyvims_seglinks.json --split 1 --out runs/pannuke_tinyvims_seglinks/split1
```

trains one split, chooses the post-processing settings on its validation fold and scores its test fold. The output
folder gets `model.pt`, `result.json` and the predictions (`val.npz`, `test.npz`). On PanNuke, splits 1, 2 and 3
train on fold 0, 1 and 2, validate on fold 1, 0 and 1, and test on fold 2, 2 and 0; the other benchmarks name their
splits in their config.

A trained model is scored with

```bash
python evaluate.py --ckpt model.pt --config configs/pannuke_tinyvims_seglinks.json --split 1 --out runs/eval
```

The trained models of the paper are downloaded from the link in `results/<run>/split<k>/checkpoint.json`
(`download`); the same file has their SHA-256.

## Speed

```bash
python -m web.web_assets export --ckpt model.pt --data data --out runs/assets
CKPT=model.pt SLIDE=slide.svs speed/run_gpu.sh
```

measures parameters, GFLOPs, memory, the time per tile, the throughput with post-processing, and a whole slide
(`speed/bench_native.py`; a CUDA GPU is needed). The slide of the paper is TCGA-GM-A2DO-01Z-00-DX1 of the Genomic
Data Commons.

## Analysis of the links

| Script | What it gives |
|---|---|
| `analysis/tables.py` | scores of the three encoders without links, with seg links and with full links |
| `analysis/class_gains.py` | gain of seg links per class |
| `analysis/ci.py` | confidence intervals from resampled test images |
| `analysis/seeds.py` | three seeds, and seg links with one part taken away |
| `analysis/probe.py` | what the features of one path add to the prediction of another path's target |
| `analysis/grad_agree.py`, `analysis/grad_loop.py` | agreement of the gradients that meet at a link |
| `analysis/maps.py`, `analysis/veto.py` | false detections that the classification path votes out |

The first four read `results/` only. The others run trained models on the 640 PanNuke test tiles that
`python -m web.web_assets export` writes (`probe.py` also needs scikit-learn).

## Browser application

The application itself (one page, the compiled WebGPU engine and the weights) is in the
[TinyCellViM-web](https://github.com/msdsn/TinyCellViM-web) repository. Its model is `pannuke_tinyvims_seglinks_full`:
trained on all three PanNuke folds, starting from the split-1 model. Its scores in `results/` are on training data and
are not results. This repository holds what measures the application.

**Time per tile and whole slides.**

```bash
python -m web.web_assets models
node speed/browser_run.mjs readout
node speed/browser_run.mjs slide he <slide.svs>
```

The first line writes the weights of the application to `web/models/he.js`. The second opens `web/readout.html` in
Chrome and writes the time per tile of the network and of the post-processing on the GPU of this computer (the page
can also be opened with a double click). The third times a whole slide in the application, for which a copy of
TinyCellViM-web is expected next to this folder (`WEB=<folder>` for another place). Node 22 or later and Chrome are
needed. The results go to `runs/browser` (`OUT=<folder>` for another place). `CHROME=<binary>` names another browser
binary, `CHROME_FLAGS` adds flags, and `HEADLESS=0` opens a window instead of headless Chrome. On Linux, WebGPU on the
real GPU needs `CHROME_FLAGS="--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --ignore-gpu-blocklist"`.

**Agreement with PyTorch.**

```bash
python -m web.web_assets export --ckpt model.pt --data data --out runs/assets
python web/serve.py --assets runs/assets --out runs/browser
python -m web.web_assets score --ckpt model.pt --assets runs/assets --maps runs/browser
```

The first line writes the model and 640 PanNuke test tiles for the browser. The second serves `web/bench.html`; open
the address it prints with `?parity=1` in Chrome, and the page writes the maps of every tile to `runs/browser`. The
third scores these maps next to those of PyTorch on the same tiles.

`web/tcv_engine.min.js` and `web/tcv_engine.global.min.js` are the compiled engine of the application; its source is
not part of this repository.

## Licence

The code and the results in this repository are released under the Apache License 2.0 with the Commons Clause (see
`LICENSE`): they are free to use, change and share, but not to sell. The trained models are bound in addition by the
terms of the benchmark they were trained on; those trained on PanNuke fall under CC BY-NC-SA 4.0, as do the two
PanNuke tiles in `web/examples/pannuke_tiles.js`.

## Acknowledgements

The TinyViM-S encoder follows [TinyViM](https://github.com/xwmaxwma/TinyViM), the ConvNeXt V2-Pico encoder
[ConvNeXt V2](https://github.com/facebookresearch/ConvNeXt-V2), and the decoder paths, loss and post-processing the
recipe of [HoVer-Net](https://github.com/vqdang/hover_net). The benchmarks are PanNuke, Lizard, MIDOG++, the
pan-tumor CD3 dataset and DeepLIIF; each has its own licence and terms of use, which also bind the models trained on it.

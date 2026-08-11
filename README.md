# Point Cloud Single Object Tracking (SOT) Survey — Figure Reproduction

Scripts and data to reproduce **all figures and benchmark tables** of the survey

> **A Survey on Single Object Tracking in Point Clouds: Paradigm Evolution, Benchmark Comparison, and Outlook**
> Luda Zhao, Zhenglei Dou, Yihua Hu, Bin Wang

This repository contains the curated literature statistics, the consolidated
KITTI / nuScenes / Waymo benchmark tables, and the plotting scripts used to
generate the paper's figures (publication volume, venue / paradigm / tier
statistics, KITTI performance evolution, cross-dataset heat map, and the
paradigm route diagrams). Everything in the core pipeline is reproducible with
only `numpy / pandas / matplotlib / seaborn` and the CSV data shipped here.

## What this repo reproduces

| Paper figure | Content | Script |
|--------------|---------|--------|
| fig01 | Annual & cumulative publication volume (2010–2026) | `scripts/plot_statistics.py` |
| fig020305 | Venue distribution + paradigm evolution + tier share (3-in-1) | `scripts/plot_statistics.py` |
| fig04 | KITTI Mean-Success evolution | `scripts/plot_statistics.py` |
| fig06 | KITTI per-category Success bars | `scripts/plot_benchmarks.py` |
| fig07 | Cross-dataset Mean-Success heat map | `scripts/plot_benchmarks.py` |
| fig12–fig14 | Paradigm route diagrams (Siamese / motion / attention) | `scripts/plot_paradigm_routes.py` |
| fig15 | Possible LLM-assisted scene-adaptive route (outlook) | `scripts/plot_paradigm_routes.py` |
| tables 1–4 | Annual / venue / paradigm / KITTI-evolution statistics | `scripts/plot_statistics.py` |
| tables 5–9 | KITTI / nuScenes / Waymo / efficiency / sparse-scene comparisons | `scripts/make_benchmark_tables.py` |
| fig08–fig11 | Real-world qualitative comparisons (BAT, M2-Track, STNet, CXTrack, TrackAny3D) | `qualitative/render_qual2_en.py` |

## Repository structure

```
point-cloud-sot-survey/
├── README.md
├── LICENSE                 # MIT
├── requirements.txt        # core dependencies
├── config.py               # central paths + headless CJK-capable plot setup
├── data/
│   ├── literature/
│   │   └── point_cloud_sot_master.csv   # curated corpus: 87 core + 24 supporting works
│   └── tables/             # tables 1-9 as CSV (regenerable)
├── scripts/
│   ├── make_benchmark_tables.py   # regenerate benchmark tables 5-9
│   ├── plot_statistics.py         # fig01, fig020305, fig04 + tables 1-4
│   ├── plot_benchmarks.py         # fig06, fig07
│   └── plot_paradigm_routes.py    # fig12-fig15
├── qualitative/            # real-scene qualitative experiments (fig08-fig11)
│   ├── README.md
│   ├── requirements.txt
│   ├── paths.py            # dataset / repo paths (env-var driven)
│   ├── metrics3d.py        # IoU / center-error metrics (standalone)
│   ├── data_loader.py      # KITTI tracking / nuScenes mini loaders
│   ├── env_setup.py        # adds tracker repositories to sys.path
│   ├── run_inference.py    # BAT / M2-Track inference (Open3DSOT)
│   ├── run_cxtrack.py      # CXTrack inference
│   ├── run_stnet.py        # STNet inference
│   ├── run_trackany.py     # TrackAny3D inference
│   ├── render_qual2.py     # Chinese renderer (fig08-fig11)
│   ├── render_qual2_en.py  # English renderer (fig08-fig11)
│   └── results/            # per-tracklet *.npz tracking results
└── output/figures/         # generated figures (git-ignored)
```

## Installation

```bash
git clone https://github.com/<you>/point-cloud-sot-survey.git
cd point-cloud-sot-survey
pip install -r requirements.txt
```

Requires **Python 3.8+**. No GPU is needed for the core figures.

## Quick start — reproduce all core figures

```bash
# 1) (re)generate the benchmark tables 5-9
python scripts/make_benchmark_tables.py

# 2) statistics figures + tables 1-4
python scripts/plot_statistics.py

# 3) benchmark comparison figures
python scripts/plot_benchmarks.py

# 4) paradigm route diagrams
python scripts/plot_paradigm_routes.py
```

All figures are written to `output/figures/` as 300-dpi PNG (plus SVG where the
paper uses vector figures). The CSV tables are written to `data/tables/`.

Each script is self-contained and path-independent: it resolves the repository
root via `config.py`, so it can be run from anywhere
(`python scripts/plot_statistics.py` from the repo root works out of the box).

## Data

* `data/literature/point_cloud_sot_master.csv` — the curated, verifiable
  literature corpus. Each row is one publication with its ID, name, title,
  year, venue, paradigm and role (`core` / `supporting`). Built from 31 Google
  Scholar query groups (search closed 31 July 2026).
* `data/tables/` — the consolidated benchmark tables:

| Table | Content |
|-------|---------|
| 1 | Annual publication volume (2010–2026) |
| 2 | Publication venue distribution |
| 3 | Paradigm evolution by year |
| 4 | KITTI Mean-Success evolution |
| 5 | KITTI Success/Precision comparison |
| 6 | nuScenes Success/Precision comparison |
| 7 | Waymo Success/Precision comparison |
| 8 | Computational efficiency (params / FLOPs / latency / FPS) |
| 9 | Sparse-scene comparison on KITTI (V2B protocol) |

All benchmark numbers are Success/Precision (%, AUC of 3D IoU / center error)
as reported by the original papers, consolidated under the CUTrack
(arXiv:2401.11204) protocol.

## Qualitative experiments (fig08–fig11)

The qualitative comparisons run the **official pretrained weights** of
BAT, M2-Track, STNet, CXTrack and TrackAny3D on local real-world KITTI
tracking and nuScenes mini sequences. This part of the repository is **not
reproducible in a bare environment**: it requires PyTorch, the external
tracker repositories and their pretrained weights, and the raw datasets.

See **[`qualitative/README.md`](qualitative/README.md)** for the full setup.
The per-tracklet results are included as `qualitative/results/*.npz`, so the
frame-wise error curves and the result tables can be inspected without
re-running the trackers.

## Notes

* The route diagrams (fig12–fig15) are schematic and drawn with pure
  matplotlib — no image assets are required.
* The `daimon_runtime` helper used by the original development scripts is a
  local runtime artifact; its role (headless matplotlib + CJK font
  registration) is replaced by the self-contained `config.setup_plot()`.

## Citation

If you find this repository useful, please cite the paper:

```bibtex
@article{zhao2026pcsotsurvey,
  title   = {A Survey on Single Object Tracking in Point Clouds: Paradigm Evolution, Benchmark Comparison, and Outlook},
  author  = {Zhao, Luda and Dou, Zhenglei and Hu, Yihua and Wang, Bin},
  year    = {2026},
  journal = {Artificial Intelligence Review},
  note    = {under review}
}
```

## License

This repository is released under the [MIT License](LICENSE).

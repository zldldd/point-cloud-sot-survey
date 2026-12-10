# Point Cloud Single Object Tracking Survey

Code, curated data, and selected figures for the survey:

**A Survey on Single Object Tracking in Point Clouds: Paradigm Evolution, Benchmark Comparison, and Outlook**

**Authors:** Luda Zhao, Zhenglei Dou, Yihua Hu, and Bin Wang  
**Journal:** *Advanced Intelligent Systems* (Wiley)  
**Manuscript ID:** 4948949  
**Status:** Under review; first revision prepared in December 2026. No publication DOI is claimed.

![Graphical abstract](paper_figures/graphical_abstract.png)

[English README](README.md) | [中文说明](README_zh-CN.md) | [Reproducibility guide](docs/REPRODUCIBILITY.md) | [Evaluation pipeline](evaluation/README.md)

## What is included

- A reproducible **16-query OpenAlex search protocol**, with 1,323 saved rows and 845 deduplicated candidates in the frozen search snapshot.
- A verified **165-entry bibliography**: 122 direct LiDAR SOT studies, 18 adjacent tracking studies, and 25 supporting works.
- Consolidated KITTI, nuScenes, Waymo, sparse-scene, and efficiency tables exported from the current manuscript.
- A **249-tracklet, 15,712-frame** local evaluation inventory, with frame-weighted metrics, tracklet-macro metrics, 5,000 complete-tracklet bootstrap replicates, condition-stratified results, and failure/recovery proxies.
- Original-CUDA versus PyTorch-fallback operator checks and representative timings.
- Runners for BAT, M2-Track, STNet, CXTrack, and TrackAny3D, with 13 compact qualitative-result arrays included for inspection.
- Selected final article figures, including an editable SVG of the taxonomy.

This repository is a code-and-data companion, not an official release of the KITTI, nuScenes, or Waymo datasets. Raw datasets, third-party tracker source trees, pretrained weights, compiled CUDA extensions, and large per-frame inference archives are not redistributed.

## Repository layout

```text
point-cloud-sot-survey/
├── README.md                   # English overview and quick start
├── README_zh-CN.md             # 中文说明
├── CITATION.cff                # Software and manuscript citation metadata
├── LICENSE                     # MIT license for the code
├── requirements.txt            # CPU-only data checks and plotting
├── requirements-qualitative.txt
├── config.py                   # Repository-relative paths and plot defaults
├── scripts/                    # Search, plotting, and snapshot validation
├── data/
│   ├── literature/             # 165-entry bibliography and corpus statistics
│   ├── search/                 # Exact queries and deduplicated candidates
│   ├── benchmarks/             # Current literature-reported benchmark tables
│   └── evaluation/             # Inventory, summaries, bootstrap, CUDA results
├── evaluation/                 # Multi-tracklet inference, aggregation, CUDA checks
├── qualitative/                # Five-tracker qualitative pipeline and small NPZ files
├── paper_figures/              # Selected figures from the current manuscript
└── docs/REPRODUCIBILITY.md     # Protocols, environment, and evidence boundaries
```

## Quick start: no GPU or raw dataset required

Python 3.10 or later is recommended.

```bash
git clone https://github.com/zldldd/point-cloud-sot-survey.git
cd point-cloud-sot-survey
python -m venv .venv
# Activate .venv using your operating system's standard command.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python scripts/validate_repository.py
python scripts/plot_literature.py
python scripts/plot_benchmarks.py
python scripts/plot_multitracklet.py
python scripts/plot_taxonomy.py
python scripts/plot_paradigm_routes.py
```

Generated figures are written to `output/figures/`, which is intentionally Git-ignored. The `paper_figures/` directory contains the selected manuscript figures for immediate viewing. Small differences in font metrics may occur across operating systems; the underlying numerical data are fixed.

The GitHub Actions workflow in `.github/workflows/validate.yml` runs the snapshot checks and all CPU-only figure scripts on every push and pull request.

## Figure reproduction map

| Current manuscript figure | Content | Command |
|---|---|---|
| Figure 1 | Annual and cumulative direct/adjacent literature volume | `python scripts/plot_literature.py` |
| Figure 2 | Venue, annual-role, and evidence-role statistics | `python scripts/plot_literature.py` |
| Figure 3 | Two-level taxonomy; SVG retains editable text | `python scripts/plot_taxonomy.py` |
| Figures 4–6 and 15 | Original technical-route and conceptual outlook diagrams | `python scripts/plot_paradigm_routes.py` |
| Figure 7(a,b) | KITTI evolution and cross-benchmark heat map | `python scripts/plot_benchmarks.py` |
| Figures 8–11 | Five-method/three-method point-cloud grids and frame-wise errors | See `qualitative/README.md`; raw data required for rendering |
| Figure 12(a–c) | Overall, stratified, and backend-sensitivity analyses | `python scripts/plot_multitracklet.py` |
| Figures 13–14 | Covariate-selected point clouds and corresponding error curves | See `evaluation/README.md`; raw data/inference arrays required |

The redundant KITTI grouped-bar chart is deliberately not generated because its values are already presented in the benchmark table.

## Re-run the literature search

```bash
python scripts/search_openalex.py --output output/search --end-date 2026-07-31
# Optional: identify your email for the OpenAlex polite pool.
python scripts/search_openalex.py --mailto your-email@example.com
```

The frozen snapshot was executed on **9 December 2026**, with eligibility from **1 January 2010 through 31 July 2026**. Each query retains the top 100 relevance-ranked records, or all available records when fewer than 100 are returned. DOI is the primary deduplication key; normalized title is used when DOI is absent. A live rerun can return different hit counts as OpenAlex changes, so the shipped CSV snapshot is the reference for manuscript arithmetic.

## Multi-tracklet evaluation snapshot

| Dataset/category | Distinct tracklets | Annotated frames | Methods with compatible released checkpoints |
|---|---:|---:|---|
| KITTI Car | 104 | 6,341 | BAT, M2-Track, STNet, CXTrack, TrackAny3D |
| KITTI Pedestrian | 62 | 6,088 | BAT, M2-Track, STNet, CXTrack, TrackAny3D |
| KITTI Van | 15 | 1,247 | STNet, CXTrack, TrackAny3D |
| KITTI Cyclist | 8 | 308 | STNet, CXTrack, TrackAny3D |
| nuScenes Car | 60 | 1,728 | BAT, M2-Track, TrackAny3D |
| **Total distinct inventory** | **249** | **15,712** | Method-specific, not a full factorial design |

The same trajectory evaluated by several methods is counted once in the distinct-tracklet total. All **19 main method–dataset/category result cells** use original CUDA. PyTorch fallback results are retained separately for paired sensitivity analysis. Three earlier single-tracklet illustrations use CPU fallback implementations and are not mixed into the main multi-tracklet table.

## Environment used for the reported local experiments

- GPU: NVIDIA GeForce RTX 4090.
- PyTorch: 2.9.1+cu126.
- NVCC: 11.5; `8.0+PTX` driver-JIT configuration.
- Success/Precision: 21 uniformly spaced thresholds under one-pass evaluation.
- Bootstrap: 5,000 replicates, resampling complete tracklets with seed 20261209.
- Latency: crop-to-box includes preprocessing and decoding; one-time model loading and raw-sequence preload are excluded.

See [the full reproducibility guide](docs/REPRODUCIBILITY.md) before comparing these values with another implementation.

## Evidence boundaries

- Literature benchmark entries are original-paper reports under disclosed protocols, not a unified retraining leaderboard.
- KITTI/nuScenes results obtained using separately trained models are cross-benchmark performance evidence. Only unchanged-weight KITTI-to-Waymo experiments are described as direct cross-dataset generalization evidence.
- The local nuScenes evaluation contains the disclosed 60 Car tracklets and is not claimed to reproduce the complete official validation benchmark.
- Recovery percentages have small evaluable denominators and are descriptive proxies, not identity-switch rates or direct template-drift measurements.
- The LLM-assisted scene-adaptive route is a conceptual, unvalidated research direction, not a deployed tracker.

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). Until a formal publication record exists, cite the manuscript as under review rather than inventing volume, issue, pages, or DOI:

```bibtex
@article{zhao2026pointcloudsot,
  title   = {A Survey on Single Object Tracking in Point Clouds: Paradigm Evolution, Benchmark Comparison, and Outlook},
  author  = {Zhao, Luda and Dou, Zhenglei and Hu, Yihua and Wang, Bin},
  journal = {Advanced Intelligent Systems},
  year    = {2026},
  note    = {Manuscript 4948949, under review}
}
```

## License and third-party resources

The repository code is released under the [MIT License](LICENSE). The selected article figures are original to the authors. External trackers, pretrained weights, and datasets remain subject to their respective licenses and terms. Please cite the original tracker and dataset publications when using them.

For questions or corrections, please open a GitHub issue in this repository.

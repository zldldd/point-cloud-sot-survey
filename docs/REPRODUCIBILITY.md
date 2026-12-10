# Reproducibility guide

## Manuscript identity

- Title: *A Survey on Single Object Tracking in Point Clouds: Paradigm Evolution, Benchmark Comparison, and Outlook*.
- Authors: Luda Zhao, Zhenglei Dou, Yihua Hu, Bin Wang.
- Journal: *Advanced Intelligent Systems* (Wiley), manuscript 4948949.
- Status: under review; first revision prepared in December 2026.

The repository snapshot matches the revised manuscript's 165-entry bibliography, 15 current figure environments, 249-tracklet inventory, and original-CUDA result policy. It does not assert formal publication metadata that have not yet been assigned.

## Literature search

The primary discovery source is OpenAlex. The frozen search was executed on 9 December 2026, covering works first eligible from 1 January 2010 through 31 July 2026. Sixteen exact query strings are stored in `data/search/query_log.csv`.

Each query saves at most the first 100 records ranked by OpenAlex relevance. Across queries, 1,323 rows were saved. Deduplication uses lowercase DOI first; when DOI is absent, a normalized lowercase title with non-word characters removed is used. This yields 845 unique candidates. Database hit counts overlap and are not summed.

Screening separates:

1. Direct LiDAR point-cloud single-object tracking.
2. Adjacent tracking tasks such as RGB-D/depth tracking, detection-based MOT, and monocular visual-language tracking.
3. Supporting works such as datasets, generic point-cloud backbones, 2D trackers, and enabling architectures.

The final bibliography has 122 direct, 18 adjacent, and 25 supporting records. The 25 supporting records are not included in the field-growth denominator. Full citations and verification links are provided in `data/literature/literature_audit_165.csv`.

A live rerun is expected to drift as the index changes:

```bash
python scripts/search_openalex.py --output output/search --end-date 2026-07-31
```

## Benchmark evidence

Success is the area under the 3D IoU threshold curve, and Precision is the area under the 0–2 m center-error threshold curve under one-pass evaluation (OPE). Literature values are reported by the original studies; they are not retrained by this repository under a single training/implementation protocol.

Tables retain category-specific/category-unified labels and protocol distinctions. Unreported values remain `n.r.`. KITTI Car weights map to Waymo Vehicle and KITTI Pedestrian weights to Waymo Pedestrian only in the disclosed unchanged-weight transfer setting. SeqTrack3D's alternative Waymo construction is not merged into that comparison. Waymo results are literature evidence, not a claim of new full-scale local Waymo training.

## Local evaluation inventory

A distinct trajectory is identified by dataset, scene or instance, target track ID, and starting frame. Repeated evaluations of one trajectory by different methods do not increase the total of 249.

- KITTI: all contiguous tracklets with at least ten annotated frames in standard test scenes 0019/0020.
- nuScenes: 60 Car tracklets selected from locally available annotated sequences using length, first-frame ego-relative distance, and mean-displacement strata, scene round-robin, and deterministic fill with seed 20261209.
- Initial distance is measured relative to the first-frame ego pose, not a global coordinate origin.

The nuScenes scope is 60 Car tracklets and 1,728 frames; it is not presented as a complete official validation-benchmark reproduction.

## Metrics and uncertainty

Local Success/Precision use 21 uniformly spaced thresholds: 0–1 for IoU and 0–2 m for center error. Both frame-weighted and tracklet-macro values are reported. Macro averaging prevents long tracklets from dominating the method summary.

Ninety-five-percent intervals use 5,000 bootstrap replicates over complete tracklets, not individual correlated frames. The selection seed is 20261209. Stratification reports initial distance, measured in-box point density, mean displacement, and occlusion separately; non-monotonic density trends are not interpreted as causal effects because covariates are entangled.

A low-overlap episode contains at least three consecutive frames with IoU < 0.1. Recovery evaluation requires at least ten remaining frames and three consecutive frames with IoU ≥ 0.5 within ten frames after the episode. The resulting rates have small evaluable denominators and are descriptive only. They are not identity-switch counts or direct template-update contamination measurements.

## Backend policy and operator comparison

The three original qualitative examples use explicitly labelled CPU fallbacks. The independent multi-tracklet main results use original CUDA for all 19 method–dataset/category cells. Fallback runs are retained only for paired sensitivity analysis on common tracklets and are not pooled into the main table.

The CUDA comparison uses:

- NVIDIA GeForce RTX 4090.
- PyTorch 2.9.1+cu126.
- NVCC 11.5 and `8.0+PTX` driver JIT.
- Original PointNet++ source at commit `b5ceb6d9ca0467ea34beb81023f96ee82228f626`.
- Original STNet voxelization source.

Ninety of 100 checks were equivalent for the old fallback functions. Ten discrepancies concerned ball query: original CUDA takes neighbors in input point order, while the old fallback sorted them by distance. The corrected input-order fallback matched all ten corresponding original-CUDA checks. This is not a claim that every PyTorch operator is universally equivalent to CUDA.

## Timing scope

Network+decode excludes point cropping. Crop-to-box includes preprocessing and decoding but excludes one-time model loading and raw-sequence preload. These values are specific to the disclosed implementation and RTX 4090 and are not directly comparable with network-only FPS values collected on other hardware.

## Validation commands

```bash
python -m pip install -r requirements.txt
python scripts/validate_repository.py
python scripts/plot_literature.py
python scripts/plot_benchmarks.py
python scripts/plot_multitracklet.py
python scripts/plot_taxonomy.py
python scripts/plot_paradigm_routes.py
```

The validator checks bibliography roles and arithmetic, query/candidate counts, current benchmark row counts and known corrected cells, per-category trajectory/frame totals, 19 original-CUDA result cells, 520 paired backend trajectories, and 100 CUDA checks. It also rejects local absolute paths in public analysis/evaluation scripts and outdated journal metadata in the README/citation files.

Full tracker inference and raw-point-cloud rendering cannot run in the CPU-only CI environment because external datasets and checkpoints are intentionally not redistributed. Their commands and expected layouts are documented in `evaluation/README.md` and `qualitative/README.md`.

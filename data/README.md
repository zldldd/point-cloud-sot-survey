# Public data snapshot

All files in this directory are small, inspectable research artifacts. Raw point-cloud datasets and pretrained model weights are deliberately excluded.

## Literature

- `literature/literature_audit_165.csv`: one row per bibliography entry, including its evidence role, full citation, identifier, and verification URL. The role counts are 122 direct LiDAR SOT, 18 adjacent tracking, and 25 supporting works.
- `literature/corpus_statistics_140.csv`: publication-year and primary-mechanism annotations for the 140 direct plus adjacent studies used in the field-growth plots. The 25 general supporting works are not included in field-growth counts.
- `literature/venue_counts.csv`: grouped venue counts for all 165 references.
- `search/query_log.csv`: the exact 16 normalized queries, database hit counts, saved counts, request URLs, and status.
- `search/deduplicated_candidates.csv`: 845 unique candidates with query provenance and best relevance rank. Screening is not inferred from the raw retrieval count.

The frozen search was executed on 9 December 2026 with eligibility through 31 July 2026. Live OpenAlex results may change; use the snapshot for manuscript arithmetic.

## Benchmarks

The five CSV files under `benchmarks/` were exported from the current manuscript rather than copied from an earlier data release. `Reference` is the bibliography number in `literature_audit_165.csv`. Success/Precision cells are percentages. `n.r.` means not reported; it is not zero.

- `kitti.csv`: 30 entries, category-specific/category-unified labels, four categories and frame-weighted Mean.
- `nuscenes.csv`: 22 entries, five categories and Mean.
- `waymo.csv`: 13 unchanged-weight KITTI-to-Waymo entries with Vehicle/Pedestrian difficulty partitions.
- `sparse_kitti.csv`: V2B sparse-scene subset results.
- `efficiency.csv`: reported network-level efficiency under heterogeneous hardware and measurement conventions.

These values are descriptive literature synthesis, not controlled retraining under one implementation.

## Evaluation

- `manifest.csv` and `manifest_enriched.csv`: 249 distinct tracklets and 15,712 annotated frames, with selection rules and measured in-box point statistics.
- `selection_protocol.json`: KITTI enumeration and deterministic nuScenes stratified selection.
- `analysis/overall_by_category.csv`: frame-weighted and tracklet-macro results, failure/recovery proxies, and timing. Main results have `operator_backend=original_cuda`.
- `analysis/bootstrap_confidence_intervals.csv`: 5,000 complete-tracklet bootstrap replicates.
- `analysis/stratified_metrics.csv`: distance, displacement, occlusion, and measured point-density strata.
- `analysis/backend_paired_sensitivity.csv`: grouped paired backend differences.
- `analysis/backend_paired_tracklets.csv`: 520 common KITTI Car trajectory comparisons used for the Figure 12(c) box plots.
- `analysis/selected_cases.json`: observed-covariate visualization cases, fixed without selecting for the best tracker outcome.
- `cuda/`: 100 operator checks, representative timings, and the original environment summary.

Large per-frame prediction arrays can be regenerated with the official datasets and tracker checkpoints. The included summaries and compact qualitative NPZ files are sufficient for the CPU-only validation and Figure 12 reproduction commands.

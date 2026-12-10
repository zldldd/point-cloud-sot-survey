"""Validate the self-contained public data snapshot without datasets, GPUs, or network access."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    for required in ['README.md', 'README_zh-CN.md', 'CITATION.cff', 'LICENSE', 'requirements.txt', 'data/literature/literature_audit_165.csv', 'data/evaluation/manifest_enriched.csv', 'paper_figures/fig03_taxonomy_editable.svg']:
        assert (ROOT / required).is_file(), required
    bibliography = rows(ROOT / 'data/literature/literature_audit_165.csv')
    roles = Counter(row['evidence_role'] for row in bibliography)
    assert len(bibliography) == 165
    assert roles == {'direct_LiDAR_SOT': 122, 'adjacent_tracking': 18, 'supporting_work': 25}
    assert [int(row['reference_number']) for row in bibliography] == list(range(1, 166))
    assert len({row['bib_key'] for row in bibliography}) == 165
    corpus = rows(ROOT / 'data/literature/corpus_statistics_140.csv')
    assert len(corpus) == 140
    assert Counter(row['evidence_role'] for row in corpus) == {'direct': 122, 'adjacent': 18}
    queries = rows(ROOT / 'data/search/query_log.csv')
    assert len(queries) == 16
    assert sum(int(row['retrieved_top_relevance_records']) for row in queries) == 1323
    assert all(row['status'] == 'success' for row in queries)
    assert len(rows(ROOT / 'data/search/deduplicated_candidates.csv')) == 845
    expected_benchmarks = {'kitti.csv': 30, 'nuscenes.csv': 22, 'waymo.csv': 13, 'sparse_kitti.csv': 4, 'efficiency.csv': 11}
    for name, expected in expected_benchmarks.items():
        assert len(rows(ROOT / 'data/benchmarks' / name)) == expected, name
    nuscenes = {row['Method']: row for row in rows(ROOT / 'data/benchmarks/nuscenes.csv')}
    waymo = {row['Method']: row for row in rows(ROOT / 'data/benchmarks/waymo.csv')}
    assert nuscenes['SC3D']['Mean'] == '20.70/20.20'
    assert waymo['V2B']['Pedestrian-Medium'] == '22.5/36.2'
    assert waymo['P2B']['Vehicle-Easy'] == '57.1/65.4'
    manifest = rows(ROOT / 'data/evaluation/manifest_enriched.csv')
    assert len(manifest) == 249
    assert len({(row['dataset'], row['tracklet_key']) for row in manifest}) == 249
    assert sum(int(row['frames_counted']) for row in manifest) == 15712
    inventory = Counter((row['dataset'], row['category']) for row in manifest)
    assert inventory == {('KITTI', 'Car'): 104, ('KITTI', 'Pedestrian'): 62, ('KITTI', 'Van'): 15, ('KITTI', 'Cyclist'): 8, ('nuScenes', 'Car'): 60}
    overall = rows(ROOT / 'data/evaluation/analysis/overall_by_category.csv')
    original = [row for row in overall if row['operator_backend'] == 'original_cuda']
    assert len(original) == 19
    assert sum(int(float(row['tracklets'])) for row in original) == 1079
    assert sum(int(float(row['frames'])) for row in original) == 71994
    paired = rows(ROOT / 'data/evaluation/analysis/backend_paired_tracklets.csv')
    assert len(paired) == 520
    assert set(Counter(row['method'] for row in paired).values()) == {104}
    cuda = json.loads((ROOT / 'data/evaluation/cuda/summary.json').read_text(encoding='utf-8'))
    assert cuda['checks'] == 100 and cuda['equivalent_checks'] == 90
    assert cuda['corrected_ball_query_all_equivalent'] is True
    checks = rows(ROOT / 'data/evaluation/cuda/operator_checks.csv')
    assert len(checks) == 100 and sum(row['equivalent'] == 'True' for row in checks) == 90
    for name in ['fig01_publication_growth.png', 'fig02_corpus_statistics.png', 'fig03_taxonomy.png', 'fig07_cross_benchmark.png', 'fig08_kitti_car_point_clouds.png', 'fig12_multitracklet_analysis.png', 'fig13_covariate_point_clouds.png', 'graphical_abstract.png']:
        assert (ROOT / 'paper_figures' / name).stat().st_size > 1000, name
    for document in ['README.md', 'README_zh-CN.md', 'CITATION.cff']:
        text = (ROOT / document).read_text(encoding='utf-8')
        assert 'Advanced Intelligent Systems' in text, document
        assert 'Artificial Intelligence Review' not in text, document
    forbidden_version = 'v1.0' + '-mini'
    for path in list((ROOT / 'scripts').glob('*.py')) + list((ROOT / 'evaluation').glob('*.py')) + list((ROOT / 'qualitative').glob('*.py')):
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'[DH]:[\\/]', text), f'Local absolute path in {path.relative_to(ROOT)}'
        assert forbidden_version not in text, f'Hard-coded nuScenes version in {path.relative_to(ROOT)}'
    report = {'status': 'PASS', 'references': len(bibliography), 'roles': dict(roles), 'queries': len(queries), 'saved_search_rows': 1323, 'deduplicated_candidates': 845, 'distinct_tracklets': len(manifest), 'annotated_frames': 15712, 'original_cuda_main_cells': len(original), 'paired_backend_tracklets': len(paired), 'cuda_checks': len(checks)}
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    main()

"""Execute the 16-query OpenAlex search and write raw responses plus deduplicated candidates."""
import argparse
import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUERIES = [
    ('Q01', '"point cloud" "single object tracking"'),
    ('Q02', 'LiDAR "single object tracking"'),
    ('Q03', '"3D single object tracking"'),
    ('Q04', '"point cloud" "Siamese tracking"'),
    ('Q05', '"point cloud" tracking transformer'),
    ('Q06', '"point cloud" tracking motion'),
    ('Q07', '"point cloud" tracking "temporal memory"'),
    ('Q08', '"point cloud" tracking voxel BEV pillar'),
    ('Q09', '"point cloud" tracking "category unified"'),
    ('Q10', '"point cloud" tracking multimodal'),
    ('Q11', '"3D visual language tracking"'),
    ('Q12', '"open vocabulary 3D tracking"'),
    ('Q13', '"point cloud" tracking Mamba'),
    ('Q14', '"point cloud" tracking "shape completion"'),
    ('Q15', '"point cloud" tracking robustness'),
    ('Q16', '"point cloud" tracking benchmark KITTI nuScenes Waymo'),
]
SELECT = 'id,doi,title,display_name,publication_year,publication_date,authorships,primary_location,type,ids,cited_by_count'


def fetch(url, query_id, timeout):
    error = None
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'PointCloudSOTSurvey/1.0'})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except Exception as exc:
            error = str(exc)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f'{query_id}: {error}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'output/search')
    parser.add_argument('--end-date', default='2026-07-31')
    parser.add_argument('--mailto', default=os.environ.get('OPENALEX_MAILTO', ''))
    parser.add_argument('--timeout', type=int, default=90)
    args = parser.parse_args()
    raw = args.output / 'openalex_raw'
    raw.mkdir(parents=True, exist_ok=True)
    records = {}
    query_rows = []
    for query_id, query in QUERIES:
        params = {
            'search': query,
            'filter': f'from_publication_date:2010-01-01,to_publication_date:{args.end_date}',
            'per-page': '100',
            'page': '1',
            'select': SELECT,
        }
        if args.mailto:
            params['mailto'] = args.mailto
        url = 'https://api.openalex.org/works?' + urllib.parse.urlencode(params)
        payload = fetch(url, query_id, args.timeout)
        retrieved = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (raw / f'{query_id}.json').write_text(json.dumps({'query_id': query_id, 'query': query, 'url': url, 'retrieved_utc': retrieved, 'response': payload}, ensure_ascii=False, indent=2), encoding='utf-8')
        results = payload.get('results', [])
        query_rows.append({'query_id': query_id, 'normalized_query': query, 'database_total_hits': payload['meta']['count'], 'retrieved_top_relevance_records': len(results), 'request_url': url, 'status': 'success'})
        for rank, work in enumerate(results, 1):
            title = work.get('title') or work.get('display_name') or ''
            normalized_title = re.sub(r'\W+', '', title.lower())
            key = 'doi:' + work['doi'].lower() if work.get('doi') else 'title:' + normalized_title
            if key not in records:
                records[key] = {'work': work, 'queries': [], 'best_rank': rank}
            records[key]['queries'].append(query_id)
            records[key]['best_rank'] = min(records[key]['best_rank'], rank)
        print(query_id, payload['meta']['count'], len(results), flush=True)
        time.sleep(.4)
    with (args.output / 'query_log.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(query_rows[0]))
        writer.writeheader()
        writer.writerows(query_rows)
    rows = []
    for key, item in records.items():
        work = item['work']
        authors = [author['author']['display_name'] for author in work.get('authorships', [])]
        location = work.get('primary_location') or {}
        source = (location.get('source') or {}).get('display_name', '')
        rows.append({'dedup_key': key, 'openalex_id': work['id'], 'doi': work.get('doi') or '', 'title': work.get('title') or '', 'authors': '; '.join(authors), 'year': work.get('publication_year'), 'date': work.get('publication_date'), 'venue': source, 'type': work.get('type'), 'cited_by': work.get('cited_by_count'), 'queries': ';'.join(item['queries']), 'best_rank': item['best_rank'], 'screening_decision': 'pending', 'screening_reason': ''})
    rows.sort(key=lambda row: (row['best_rank'], row['title'].lower()))
    with (args.output / 'deduplicated_candidates.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'database': 'OpenAlex', 'search_window': f'2010-01-01 through {args.end_date}', 'queries': len(QUERIES), 'per_query_retrieval': 'top 100 by relevance', 'raw_retrieved_rows': sum(row['retrieved_top_relevance_records'] for row in query_rows), 'deduplicated_candidates': len(rows), 'executed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (args.output / 'search_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

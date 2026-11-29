"""Append unseen product reviews to test while preserving existing assignments."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from model_data import load_reviews, fingerprint, read_splits, _review_text_keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--splits', required=True)
    parser.add_argument('--new-data', required=True)
    parser.add_argument('--output-data', required=True)
    parser.add_argument('--output-splits', required=True)
    args = parser.parse_args()
    output_data, output_splits = Path(args.output_data), Path(args.output_splits)
    report_path = output_splits.with_suffix('.preparation.json')
    if any(p.exists() for p in (output_data, output_splits, report_path)):
        raise FileExistsError('Choose fresh output paths for this dataset version')
    base = load_reviews(args.data, require_annotations=True)
    new = load_reviews(args.new_data, require_annotations=True)
    parent = json.loads(Path(args.splits).read_text(encoding='utf-8'))
    records = pd.DataFrame(parent['records'])
    if set(base.review_id) != set(records.review_id):
        raise ValueError('Base dataset review membership differs from the parent manifest')
    if set(base.review_id) & set(new.review_id):
        raise ValueError('New review IDs overlap existing reviews')
    if set(base.product_id) & set(new.product_id):
        raise ValueError('New products overlap existing products')
    base_keys = set(_review_text_keys(base))
    duplicates = _review_text_keys(new).isin(base_keys)
    excluded = new.loc[duplicates, ['review_id', 'product_id', 'review_text']].to_dict('records')
    accepted = new.loc[~duplicates].copy()
    if accepted.empty:
        raise ValueError('No unseen reviews remain')
    combined = pd.concat([base, accepted], ignore_index=True)
    additions = accepted[['review_id', 'product_id']].assign(partition='test', fold=-1)
    payload = {**parent, 'dataset_sha256': fingerprint(combined),
               'records': parent['records'] + additions.to_dict('records'),
               'parent_manifest': str(Path(args.splits)),
               'parent_dataset_sha256': parent['dataset_sha256']}
    payload['counts'] = pd.Series([r['partition'] for r in payload['records']]).value_counts().to_dict()
    # Validate all original membership, fold, product and duplicate constraints before publishing.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory) / 'splits.json'
        temporary.write_text(json.dumps(payload), encoding='utf-8')
        assigned = read_splits(combined, temporary)
    with Path(args.data).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        raw_base = list(reader)
    with Path(args.new_data).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != columns:
            raise ValueError('CSV columns differ')
        accepted_ids = set(accepted.review_id)
        raw_new = [row for row in reader if row['review_id'] in accepted_ids]
    report = {
        'added_reviews': len(accepted), 'added_products': int(accepted.product_id.nunique()),
        'excluded_duplicates': excluded,
        'base_content_matches_parent_fingerprint': fingerprint(base) == parent['dataset_sha256'],
        'base_dataset_sha256': fingerprint(base),
        'partitions': assigned.groupby('partition').agg(reviews=('review_id', 'count'),
                                                      products=('product_id', 'nunique')).to_dict('index'),
        'trained_model_evaluation': 'Exact-fingerprint evaluators require explicit external-test support. Do not change trained metadata to bypass provenance checks.',
    }
    output_data.parent.mkdir(parents=True, exist_ok=True)
    output_splits.parent.mkdir(parents=True, exist_ok=True)
    with output_data.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(raw_base + raw_new)
    output_splits.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    load_reviews(output_data, require_annotations=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

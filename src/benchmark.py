"""Sample-level group-held-out representation comparison."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

META = ('sample_id', 'group', 'label')

def read_table(path):
    with open(path, newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not set(META) <= set(fields):
            raise ValueError(f'{path}: unique columns and sample_id, group, label required')
        features = [field for field in fields if field not in META]
        if not features:
            raise ValueError(f'{path}: no feature columns')
        rows = list(reader)
    records = {}
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'{path}: malformed row')
        sample, group, label = (row[key].strip() for key in META)
        if not all((sample, group, label)) or sample in records:
            raise ValueError(f'{path}: empty metadata or duplicated sample ID')
        x = np.asarray([float(row[key]) for key in features], dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f'{path}: features must be finite')
        records[sample] = (group, label, x)
    if not records:
        raise ValueError(f'{path}: no samples')
    return records

def evaluate(tables, pca_components=10):
    if pca_components < 1:
        raise ValueError('PCA components must be positive')
    if not tables:
        raise ValueError('At least one representation required')
    first = next(iter(tables.values()))
    ids = sorted(first)
    groups = np.array([first[s][0] for s in ids])
    labels = np.array([first[s][1] for s in ids])
    classes = set(labels)
    if len(classes) < 2 or len(set(groups)) < 2:
        raise ValueError('At least two labels and two groups required')
    splits = list(LeaveOneGroupOut().split(ids, labels, groups))
    for train, test in splits:
        if set(labels[train]) != classes:
            raise ValueError(f'Training fold lacks a class when holding out {groups[test[0]]}')
    predictions, folds, summary = [], [], []
    for name, table in tables.items():
        if set(table) != set(ids) or any(table[s][:2] != first[s][:2] for s in ids):
            raise ValueError(f'{name}: sample IDs or metadata do not match')
        X = np.stack([table[s][2] for s in ids])
        for method in ('scaled_logistic', 'pca_logistic'):
            pooled = np.empty(len(ids), dtype=object)
            for train, test in splits:
                components = min(pca_components, X.shape[1], len(train)-1)
                stages = [StandardScaler()]
                if method == 'pca_logistic':
                    stages.append(PCA(n_components=components, svd_solver='full'))
                stages.append(LogisticRegression(max_iter=3000, random_state=0))
                pipeline = make_pipeline(*stages)
                pipeline.fit(X[train], labels[train])
                pred = pipeline.predict(X[test])
                pooled[test] = pred
                group = groups[test[0]]
                folds.append(dict(representation=name, method=method, held_out_group=group,
                                  n_train=len(train), n_test=len(test),
                                  pca_components=components if method=='pca_logistic' else '',
                                  accuracy=float(accuracy_score(labels[test], pred))))
                for i, p in zip(test, pred):
                    predictions.append(dict(representation=name, method=method,
                                            sample_id=ids[i], group=group,
                                            observed=labels[i], predicted=p))
            subset = [r['accuracy'] for r in folds if r['representation']==name and r['method']==method]
            summary.append(dict(representation=name, method=method, n_samples=len(ids),
                                n_groups=len(splits), pooled_accuracy=float(accuracy_score(labels, pooled)),
                                pooled_balanced_accuracy=float(balanced_accuracy_score(labels, pooled)),
                                mean_group_accuracy=float(np.mean(subset))))
    return predictions, folds, summary

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--representation', action='append', required=True, metavar='NAME=CSV')
    parser.add_argument('--pca-components', type=int, default=10)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tables = {}
    for spec in args.representation:
        name, sep, path = spec.partition('=')
        if not sep or not name or not path or name in tables:
            parser.error('Use unique NAME=CSV specifications')
        tables[name] = read_table(path)
    predictions, folds, summary = evaluate(tables, args.pca_components)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('predictions', predictions), ('folds', folds), ('summary', summary)]:
        write_csv(args.out / f'{name}.csv', rows)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()

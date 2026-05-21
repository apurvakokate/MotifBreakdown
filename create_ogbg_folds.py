#!/usr/bin/env python3
"""
create_ogbg_folds.py
====================
Create fold split files for OGB graph datasets. Each file assigns each dataset
index to train/valid/test randomly (per fold), without reordering or shuffling
the dataset. Thus dataset index i always corresponds to row i in mapping/mol.csv.gz
and the SMILES mapping stays correct.

Splits: 80% train, 10% valid, 10% test (same as CSV-based folds).
Output: datasets/FOLDS/ogbg_<name>_fold_<k>.json for k in 0..4 (5 folds).

Usage:
  python create_ogbg_folds.py --data-dir /path/to/ogb --dataset ogbg_molbbbp
  python create_ogbg_folds.py --data-dir /path/to/ogb  # all known ogbg molecular datasets
"""

import os
import json
import argparse
from pathlib import Path

import numpy as np

try:
    from ogb.graphproppred import PygGraphPropPredDataset
    OGB_AVAILABLE = True
except ImportError:
    OGB_AVAILABLE = False

# Known OGBG molecular dataset names (underscore form, e.g. ogbg_molbbbp)
OGBG_DATASETS = [
    "ogbg_molhiv",
    "ogbg_moltox21",
    "ogbg_molbace",
    "ogbg_molbbbp",
    "ogbg_molclintox",
    "ogbg_molsider",
]

FOLD_DIR = "datasets/FOLDS"
TRAIN_FRAC = 0.8
VALID_FRAC = 0.1
TEST_FRAC = 0.1


def get_dataset_size(data_dir: Path, dataset_name: str) -> int:
    """Return number of graphs (use mapping/mol.csv.gz when present so ogb is optional)."""
    data_dir = Path(data_dir)
    mol_csv = data_dir / dataset_name / "mapping" / "mol.csv.gz"
    if mol_csv.exists():
        import pandas as pd
        df = pd.read_csv(mol_csv)
        return len(df)
    if not OGB_AVAILABLE:
        raise RuntimeError("ogb not installed and mapping/mol.csv.gz not found; cannot get size.")
    name = "-".join(dataset_name.split("_"))
    dataset = PygGraphPropPredDataset(root=str(data_dir), name=name)
    return len(dataset)


def create_fold_indices(N: int, fold: int, train_frac=TRAIN_FRAC, valid_frac=VALID_FRAC, test_frac=TEST_FRAC):
    """
    Assign indices 0..N-1 to train/valid/test with a fixed seed per fold.
    Dataset order is never changed; only the split is randomized.
    """
    assert abs(train_frac + valid_frac + test_frac - 1.0) < 1e-6
    rng = np.random.default_rng(fold)
    idx = np.arange(N, dtype=np.int64)
    rng.shuffle(idx)
    n_train = int(N * train_frac)
    n_valid = int(N * valid_frac)
    n_test = N - n_train - n_valid
    train_idx = idx[:n_train].tolist()
    valid_idx = idx[n_train : n_train + n_valid].tolist()
    test_idx = idx[n_train + n_valid :].tolist()
    return {"train": train_idx, "valid": valid_idx, "test": test_idx}


def create_folds_for_dataset(
    data_dir: Path,
    dataset_name: str,
    folds: list,
    output_dir: Path,
) -> list:
    """Create fold JSON files for one ogbg dataset. Returns list of created file paths."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        N = get_dataset_size(data_dir, dataset_name)
    except Exception as e:
        print(f"  Skip {dataset_name}: could not get size ({e})")
        return []
    created = []
    for fold in folds:
        out_path = output_dir / f"{dataset_name}_fold_{fold}.json"
        if out_path.exists():
            print(f"  {out_path.name}: already exists, skipping")
            continue
        split = create_fold_indices(N, fold)
        with open(out_path, "w") as f:
            json.dump(split, f, indent=0)
        created.append(str(out_path))
        print(f"  {out_path.name}: N={N}, train={len(split['train'])}, valid={len(split['valid'])}, test={len(split['test'])}")
    return created


def main():
    parser = argparse.ArgumentParser(description="Create fold split files for OGBG datasets")
    parser.add_argument("--data-dir", type=str, required=True, help="Root directory of OGB data (e.g. where ogbg_molbbbp/ lives)")
    parser.add_argument("--dataset", type=str, default=None, help="Single dataset (e.g. ogbg_molbbbp); if omitted, create for all OGBG_DATASETS")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated fold indices (default: 0,1,2,3,4)")
    parser.add_argument("--output-dir", type=str, default=FOLD_DIR, help=f"Output directory for JSON files (default: {FOLD_DIR})")
    args = parser.parse_args()

    if not OGB_AVAILABLE:
        print("Note: 'ogb' not installed. Dataset size will be read from mapping/mol.csv.gz only.")

    folds = [int(x.strip()) for x in args.folds.split(",")]
    output_dir = Path(args.output_dir)
    data_dir = Path(args.data_dir)

    if args.dataset:
        datasets = [args.dataset]
    else:
        datasets = OGBG_DATASETS

    print(f"Creating fold files in {output_dir} for datasets: {datasets}")
    all_created = []
    for dataset_name in datasets:
        print(f"\n{dataset_name}:")
        created = create_folds_for_dataset(data_dir, dataset_name, folds, output_dir)
        all_created.extend(created)
    print(f"\nCreated {len(all_created)} fold file(s).")
    return all_created


if __name__ == "__main__":
    main()

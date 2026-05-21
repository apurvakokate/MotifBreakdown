#!/usr/bin/env python3
"""
run_create_vocab.py
==================
Standalone script to load datasets (CSV or ogbg), fragment with BRICS/RBRICS,
apply optional filtering (global and/or minority thresholding), save pickle
artifacts using CHOSEN_THRESHOLD, and generate vocab size / node coverage
plots across thresholds.

Usage:
  # No thresholding
  python run_create_vocab.py --dataset Mutagenicity --fold 0 --algorithm BRICS --mode nofilter
  python run_create_vocab.py --dataset Mutagenicity --fold 0 --algorithm RBRICS --mode nofilter

  # Global threshold only (use CHOSEN_THRESHOLD percentile)
  python run_create_vocab.py --dataset BBBP --fold 0 --algorithm BRICS --mode global_only
  python run_create_vocab.py --dataset BBBP --fold 0 --algorithm RBRICS --mode global_only

  # Minority + global thresholding
  python run_create_vocab.py --dataset BBBP --fold 0 --algorithm BRICS --mode minority_global
  python run_create_vocab.py --dataset BBBP --fold 0 --algorithm RBRICS --mode minority_global

  # OGB (single split; fold 0 used for output naming)
  python run_create_vocab.py --dataset ogbg_molbbbp --fold 0 --algorithm RBRICS --mode nofilter --data-dir /path/to/ogb

  # All datasets at once: one CSV + one combined plot (all datasets in same figure)
  python run_create_vocab.py --all-datasets --fold 0 --algorithm RBRICS --mode nofilter
  python run_create_vocab.py --all-datasets --fold 0 --algorithm BRICS --mode minority_global --sweep-plots

  # All datasets, all modes, all folds (0-4): artifacts under output_dir/<mode>/, one CSV per (mode, fold)
  python run_create_vocab.py --all-datasets --all-modes --all-folds --algorithm RBRICS
  python run_create_vocab.py --all-datasets --all-modes --all-folds --include-ogbg --data-dir /path/to/ogb --sweep-plots
"""

import os
import sys
import json
import pickle
import argparse
import time
import math
import importlib
from pathlib import Path
from copy import deepcopy
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec

import CONSTANTS
from Utils.Utils_vocab import (
    get_lookup_tables,
    compute_node_coverage,
    simplified_reindex_data,
)
from Utils.Utils_Train import get_masked_graphs_from_list_for_each_motif

# CSV-based datasets use DataLoader
from DataLoader import MolDataset

# OGB (optional)
try:
    from ogb.graphproppred import PygGraphPropPredDataset
    OGB_AVAILABLE = True
except ImportError:
    OGB_AVAILABLE = False

DATASET_COLUMN = CONSTANTS.DATASET_COLUMN
DATASET_TYPE = CONSTANTS.DATASET_TYPE
PERCENT_THRESHOLDS = CONSTANTS.PERCENT_THRESHOLDS
IMBALANCE_MARGIN = 0.6
REGRESSION_DATASETS = ['Lipophilicity', 'esol']
MULTI_LABEL_DATASETS = ['tox21']
OGB_REGRESSION_DATASETS = []  # e.g. ogbg_molesol if added
OGB_MULTI_LABEL_DATASETS = ['ogbg_moltox21']

# For --all-datasets / --all-modes
ALL_DATASETS_CSV = list(DATASET_COLUMN.keys())
OGBG_DATASETS = [
    "ogbg_molhiv", "ogbg_moltox21", "ogbg_molbace", "ogbg_molbbbp",
    "ogbg_molclintox", "ogbg_molsider",
]
MODES = ['nofilter', 'global_only', 'minority_global']
FOLDS = [0, 1, 2, 3, 4]


def get_chosen_threshold(dataset_name: str, algorithm: str) -> float:
    """CHOSEN_THRESHOLD for (dataset, algorithm); 0.5 for ogbg."""
    if 'ogbg' in dataset_name:
        return getattr(CONSTANTS, 'OGB_CHOSEN_THRESHOLD', 0.5)
    return CONSTANTS.CHOSEN_THRESHOLD.get(algorithm, {}).get(dataset_name, 0.5)


# -----------------------------------------------------------------------------
# OGB dataset loading (with SMILES)
# -----------------------------------------------------------------------------

class OGBDatasetWithSmiles:
    """OGB dataset wrapper that attaches .smiles to each item."""

    def __init__(self, ogb_dataset, smiles_list):
        self._dataset = ogb_dataset
        self._smiles = list(smiles_list)
        assert len(self._smiles) == len(self._dataset)

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        if hasattr(idx, 'dtype') and getattr(idx, 'dtype', None) == np.dtype('bool'):
            return ListDataset([self[i] for i in np.where(idx)[0]])
        if isinstance(idx, slice):
            return ListDataset([self[i] for i in range(*idx.indices(len(self)))])
        idx = int(idx.item() if hasattr(idx, 'item') else idx)
        data = self._dataset[idx]
        data.smiles = self._smiles[idx]
        return data

    def get_idx_split(self):
        return self._dataset.get_idx_split()


class ListDataset:
    """List-like wrapper with boolean/slice indexing and __add__ for get_lookup_tables."""

    def __init__(self, data_list):
        self._list = list(data_list)

    def __len__(self):
        return len(self._list)

    def __getitem__(self, idx):
        if hasattr(idx, 'dtype') and getattr(idx, 'dtype', None) == np.dtype('bool'):
            return ListDataset([self._list[i] for i in np.where(idx)[0]])
        if isinstance(idx, slice):
            return ListDataset(self._list[idx])
        return self._list[idx]

    def __add__(self, other):
        if isinstance(other, ListDataset):
            return ListDataset(self._list + other._list)
        return ListDataset(self._list + list(other))

    def __iter__(self):
        return iter(self._list)


def load_ogbg_fold_split(dataset_name: str, fold: int, fold_dir: str = "datasets/FOLDS"):
    """Load {train, valid, test} indices from fold JSON; None if missing."""
    path = Path(fold_dir) / f"{dataset_name}_fold_{fold}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_ogbg_dataset(data_dir: Path, dataset_name: str, fold: int = 0, fold_dir: str = "datasets/FOLDS"):
    """Load OGB dataset, attach SMILES from mapping/mol.csv.gz; return (train, valid, test) ListDatasets. Uses fold JSON or get_idx_split()."""
    if not OGB_AVAILABLE:
        raise RuntimeError("ogb package not installed; cannot load ogbg datasets.")
    # OGB name uses dash: ogbg_molbbbp -> ogbg-molbbbp
    name = '-'.join(dataset_name.split('_'))
    dataset = PygGraphPropPredDataset(root=str(data_dir), name=name)
    n_dataset = len(dataset)
    mol_csv = data_dir / dataset_name / 'mapping' / 'mol.csv.gz'
    if mol_csv.exists():
        df_mol = pd.read_csv(mol_csv)
        if 'smiles' in df_mol.columns and len(df_mol) == n_dataset:
            # Strict 1-1: row i = dataset index i (no shuffle)
            smiles_list = [str(df_mol['smiles'].iloc[i]) for i in range(n_dataset)]
            dataset = OGBDatasetWithSmiles(dataset, smiles_list)
        else:
            print("[WARNING] ogbg: SMILES not attached (missing column or size mismatch).")
    else:
        print("[WARNING] ogbg: mapping/mol.csv.gz not found; SMILES not set.")
    split_idx = load_ogbg_fold_split(dataset_name, fold, fold_dir)
    if split_idx is None:
        split_idx = dataset.get_idx_split()
        # get_idx_split returns tensors; ensure lists of int for indexing
        split_idx = {
            k: v.tolist() if hasattr(v, 'tolist') else list(v)
            for k, v in split_idx.items()
        }
    train_list = ListDataset([dataset[i] for i in split_idx['train']])
    valid_list = ListDataset([dataset[i] for i in split_idx['valid']])
    test_list = ListDataset([dataset[i] for i in split_idx['test']])
    return train_list, valid_list, test_list


def load_csv_dataset(dataset_name: str, fold: int):
    """Load train/valid/test MolDatasets from datasets/FOLDS/{name}_{fold}.csv."""
    label_col = DATASET_COLUMN[dataset_name]
    csv_path = f"datasets/FOLDS/{dataset_name}_{fold}.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fold CSV not found: {csv_path}")
    training_data = MolDataset(root=".", split='training', csv_file=csv_path, label_col=label_col)
    validation_data = MolDataset(root=".", split='valid', csv_file=csv_path, label_col=label_col)
    test_data = MolDataset(root=".", split='test', csv_file=csv_path, label_col=label_col)
    return training_data, validation_data, test_data


def load_dataset(dataset_name: str, fold: int, data_dir: Path, fold_dir: str = "datasets/FOLDS"):
    """(training_data, validation_data, test_data, is_ogbg)."""
    if 'ogbg' in dataset_name:
        train, valid, test = load_ogbg_dataset(data_dir, dataset_name, fold=fold, fold_dir=fold_dir)
        return train, valid, test, True
    train, valid, test = load_csv_dataset(dataset_name, fold)
    return train, valid, test, False


def _ogbg_label_to_scalar(y):
    """Return int 0/1 if y is a single scalar label; else None (multi-task or non-binary)."""
    if y is None:
        return None
    n = getattr(y, 'numel', lambda: len(y))()
    if n != 1:
        return None
    if hasattr(y, 'item'):
        lbl = int(y.item())
    else:
        flat = y.flatten() if hasattr(y, 'flatten') else y
        lbl = int(flat[0])
    return lbl if lbl in (0, 1) else None


def build_ogbg_df(training_data, validation_data):
    """
    Build a DataFrame with columns [smiles, group, label] from OGB train/val datasets
    so minority thresholding and stats can use the same interface as CSV. Returns (df, label_col)
    or (None, None) if labels are not single-task binary 0/1 (e.g. multi-task like molclintox, molsider).
    """
    rows = []
    for d in list(training_data):
        smiles = getattr(d, 'smiles', None) or (d['smiles'] if isinstance(d, dict) else None)
        if smiles is None:
            continue
        lbl = _ogbg_label_to_scalar(getattr(d, 'y', None))
        if lbl is None:
            return None, None
        rows.append({'smiles': smiles, 'group': 'training', 'label': lbl})
    for d in list(validation_data):
        smiles = getattr(d, 'smiles', None) or (d['smiles'] if isinstance(d, dict) else None)
        if smiles is None:
            continue
        lbl = _ogbg_label_to_scalar(getattr(d, 'y', None))
        if lbl is None:
            return None, None
        rows.append({'smiles': smiles, 'group': 'valid', 'label': lbl})
    if not rows:
        return None, None
    return pd.DataFrame(rows), ['label']


# -----------------------------------------------------------------------------
# Filtering (matches 0_CreateMotifVocab.ipynb). N = len(train)+len(val). Lookup values are
# motif_str until simplified_reindex_data() mutates them to (motif_str, idx) — use motif[0] if tuple.
# -----------------------------------------------------------------------------

def compute_total_counts(data_lookup, lookup_obj):
    """Weighted counts: 1/length per occurrence; val may be (motif_str, idx)."""
    total_counts = Counter()
    for _, node2motif in data_lookup.items():
        for motif in node2motif.values():
            motif_str = motif[0] if isinstance(motif, tuple) else motif
            length = lookup_obj.motifs_length.get(motif_str, 1)
            total_counts[motif_str] += 1.0 / length
    return dict(total_counts)


def count_labels_trainval(training_data, validation_data):
    """(n0, n1) from iterating train+val and reading .y; n0+n1 = N. (None, None) if not binary."""
    def _get_label(d):
        y = getattr(d, 'y', None)
        if y is None:
            return None
        n = getattr(y, 'numel', lambda: len(y))()
        if n != 1:
            return None  # multi-task or non-scalar
        if hasattr(y, 'item'):
            lbl = int(y.item())
        else:
            flat = y.flatten() if hasattr(y, 'flatten') else y
            lbl = int(flat[0])
        return lbl if lbl in (0, 1) else None

    n0, n1 = 0, 0
    for d in list(training_data) + list(validation_data):
        lbl = _get_label(d)
        if lbl is None or lbl not in (0, 1):
            return None, None
        if lbl == 0:
            n0 += 1
        else:
            n1 += 1
    return n0, n1


def compute_weighted_motif_counts(data_lookup, motif_lengths):
    """Weighted counts 1/length per node; use val[0] if val is tuple (after reindex)."""
    total_counts = Counter()
    for graph_str, node2motif in data_lookup.items():
        motif_counts_local = Counter()
        for node_id, motif_str in node2motif.items():
            if isinstance(motif_str, tuple):
                motif_str = motif_str[0]
            length = motif_lengths.get(motif_str, 1)
            motif_counts_local[motif_str] += 1.0 / length
        for motif_str, local_freq in motif_counts_local.items():
            total_counts[motif_str] += local_freq
    return dict(total_counts)


def compute_unique_stats(motif_list, motif_lengths, motif_counts, lengths_for_mean=None):
    """Mean length (from lengths_for_mean or motif_lengths) and mean freq over motif_counts."""
    length_dict = lengths_for_mean if lengths_for_mean is not None else motif_lengths
    lengths = list(length_dict.values()) if length_dict else []
    mean_length = float(np.mean(lengths)) if lengths else 0.0
    freqs = [motif_counts[m] for m in motif_list if m in motif_counts]
    mean_freq = float(np.mean(freqs)) if freqs else 0.0
    return mean_length, mean_freq


def compute_all_motifs_stats_tv(data_lookup, full_motif_lengths):
    """Per-occurrence mean length and per-motif-type mean weighted count over train+val."""
    all_lengths = []
    motif_freq_sum = Counter()
    for graph_str, node2motif in data_lookup.items():
        for node_id, motif_str in node2motif.items():
            if isinstance(motif_str, tuple):
                motif_str = motif_str[0]
            length = full_motif_lengths.get(motif_str, 1)
            all_lengths.append(length)
            motif_freq_sum[motif_str] += 1.0 / length
    mean_length_all = np.mean(all_lengths) if all_lengths else 0.0
    freq_vals = list(motif_freq_sum.values())
    mean_freq_all = np.mean(freq_vals) if freq_vals else 0.0
    return mean_length_all, mean_freq_all


def compute_per_occurrence_stats(data_lookup, motif_lengths, vocab_filter=None):
    """
    Same as run_dictionary_creation.compute_per_occurrence_stats: length = one entry per
    (graph, unique motif); freq = per-motif-type weighted sum. Returns mean_length, std_length,
    mean_freq, std_freq, n_occurrences. If vocab_filter is set, only count motifs in that set.
    """
    all_lengths = []
    motif_freq_sum = Counter()
    for graph_str, node2motif in data_lookup.items():
        motif_counts_local = Counter()
        for node_id, motif_str in node2motif.items():
            if isinstance(motif_str, tuple):
                motif_str = motif_str[0]
            if vocab_filter is not None and motif_str not in vocab_filter:
                continue
            length = motif_lengths.get(motif_str, 1)
            motif_counts_local[motif_str] += 1.0 / length
        for motif_str in motif_counts_local:
            all_lengths.append(motif_lengths.get(motif_str, 1))
        for motif_str, local_freq in motif_counts_local.items():
            motif_freq_sum[motif_str] += local_freq
    mean_length = np.mean(all_lengths) if all_lengths else 0.0
    std_length = np.std(all_lengths, ddof=0) if all_lengths else 0.0
    freq_vals = list(motif_freq_sum.values())
    mean_freq = np.mean(freq_vals) if freq_vals else 0.0
    std_freq = np.std(freq_vals, ddof=0) if freq_vals else 0.0
    return mean_length, std_length, mean_freq, std_freq, len(all_lengths)


def _motif_str(val):
    """Normalize lookup entry to motif string."""
    return val[0] if isinstance(val, tuple) else val


def compute_length_distribution_stats(motif_lengths: dict):
    """Fragment-length summary stats for motifs in vocabulary."""
    lengths = [int(v) for v in motif_lengths.values() if v is not None]
    if not lengths:
        return {
            'frag_len_mean': 0.0,
            'frag_len_median': 0.0,
            'frag_len_p90': 0.0,
            'frag_len_max': 0.0,
            'frag_tiny_frac_lt3': 0.0,
            'frag_oversized_frac_gt12': 0.0,
        }
    arr = np.asarray(lengths, dtype=float)
    return {
        'frag_len_mean': float(np.mean(arr)),
        'frag_len_median': float(np.median(arr)),
        'frag_len_p90': float(np.percentile(arr, 90)),
        'frag_len_max': float(np.max(arr)),
        'frag_tiny_frac_lt3': float(np.mean(arr < 3)),
        'frag_oversized_frac_gt12': float(np.mean(arr > 12)),
    }


def compute_frequency_diversity_stats(data_lookup, motif_filter=None):
    """
    Frequency/diversity stats on motif assignments.
    motif_filter: optional set/list of motifs to include.
    """
    motif_filter = set(motif_filter) if motif_filter is not None else None
    counts = Counter()
    total = 0
    for node2motif in data_lookup.values():
        for val in node2motif.values():
            m = _motif_str(val)
            if motif_filter is not None and m not in motif_filter:
                continue
            counts[m] += 1
            total += 1

    if total == 0 or not counts:
        return {
            'motif_unique_used': 0,
            'motif_singleton_ratio': 0.0,
            'motif_entropy': 0.0,
            'motif_entropy_norm': 0.0,
            'motif_top20_dominance': 0.0,
            'motifs_for_95pct_mass': 0,
            'motifs_for_95pct_mass_ratio': 0.0,
        }

    probs = np.asarray([c / total for c in counts.values()], dtype=float)
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    max_entropy = float(math.log(len(counts))) if len(counts) > 1 else 1.0
    top20 = float(sum(sorted(counts.values(), reverse=True)[:20]) / total)
    singletons = sum(1 for c in counts.values() if c == 1)
    sorted_counts = np.asarray(sorted(counts.values(), reverse=True), dtype=float)
    cumsum = np.cumsum(sorted_counts) / float(total)
    motifs_for_95 = int(np.searchsorted(cumsum, 0.95) + 1)
    return {
        'motif_unique_used': int(len(counts)),
        'motif_singleton_ratio': float(singletons / len(counts)),
        'motif_entropy': entropy,
        'motif_entropy_norm': float(entropy / max_entropy) if max_entropy > 0 else 0.0,
        'motif_top20_dominance': top20,
        'motifs_for_95pct_mass': motifs_for_95,
        'motifs_for_95pct_mass_ratio': float(motifs_for_95 / len(counts)),
    }


def compute_motifs_per_molecule(graph_motifidx: dict):
    """Mean/std motif count per graph using indexed motifs only."""
    if not graph_motifidx:
        return 0.0, 0.0
    vals = [len(v) for v in graph_motifidx.values()]
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=float)
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def compute_test_oov_stats(test_lookup):
    """OOV on test set after reindex: idx=None is OOV."""
    total_nodes = 0
    oov_nodes = 0
    oov_motifs = set()
    for node2motif in test_lookup.values():
        for val in node2motif.values():
            motif = _motif_str(val)
            idx = val[1] if isinstance(val, tuple) and len(val) > 1 else None
            total_nodes += 1
            if idx is None:
                oov_nodes += 1
                oov_motifs.add(motif)
    if total_nodes == 0:
        return 0.0, 0
    return float(oov_nodes / total_nodes), int(len(oov_motifs))


def compute_fragment_chemistry_profile(motif_list):
    """Motif chemistry profile from motif SMILES strings (if RDKit available)."""
    try:
        Chem = importlib.import_module('rdkit.Chem')
    except Exception:
        return {
            'frag_ring_frac': np.nan,
            'frag_fused_ring_frac': np.nan,
            'frag_hetero_frac': np.nan,
            'frag_nitrogen_frac': np.nan,
            'frag_invalid_smiles_frac': np.nan,
        }
    valid = 0
    invalid = 0
    has_ring = 0
    has_fused_ring = 0
    has_hetero = 0
    has_nitrogen = 0
    for m in motif_list:
        mol = Chem.MolFromSmiles(m)
        if mol is None:
            invalid += 1
            continue
        valid += 1
        atoms = mol.GetAtoms()
        atom_nums = {a.GetAtomicNum() for a in atoms}
        if any(a.IsInRing() for a in atoms):
            has_ring += 1
        if 7 in atom_nums:
            has_nitrogen += 1
        if any(a not in (1, 6) for a in atom_nums):
            has_hetero += 1
        rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
        fused = False
        for i in range(len(rings)):
            for j in range(i + 1, len(rings)):
                if len(rings[i].intersection(rings[j])) >= 2:
                    fused = True
                    break
            if fused:
                break
        if fused:
            has_fused_ring += 1
    denom = max(valid, 1)
    total = max(len(motif_list), 1)
    return {
        'frag_ring_frac': float(has_ring / denom),
        'frag_fused_ring_frac': float(has_fused_ring / denom),
        'frag_hetero_frac': float(has_hetero / denom),
        'frag_nitrogen_frac': float(has_nitrogen / denom),
        'frag_invalid_smiles_frac': float(invalid / total),
    }


def save_method_comparison(stats_rows: list, output_dir: Path, prefix: str):
    """Write method-comparison CSV and summary panel plot."""
    if not stats_rows:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(stats_rows)
    if 'algorithm' not in df.columns or 'mode' not in df.columns:
        return

    df = df.copy()
    df['method'] = df['algorithm'].astype(str) + "|" + df['mode'].astype(str)
    csv_path = output_dir / f"{prefix}_method_comparison.csv"
    df.to_csv(csv_path, index=False)

    if len(df) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    cov_df = df.sort_values('node_cov_test', ascending=False)
    axes[0].bar(cov_df['method'], cov_df['node_cov_test'])
    axes[0].set_title("Test Node Coverage")
    axes[0].set_ylabel("Coverage")
    axes[0].tick_params(axis='x', labelrotation=35)

    oov_df = df.sort_values('test_oov_rate')
    axes[1].bar(oov_df['method'], oov_df['test_oov_rate'])
    axes[1].set_title("Test OOV Rate")
    axes[1].set_ylabel("OOV node fraction")
    axes[1].tick_params(axis='x', labelrotation=35)

    scatter_df = df.dropna(subset=['runtime_sec'])
    axes[2].scatter(scatter_df['vocab_size'], scatter_df['runtime_sec'])
    for _, row in scatter_df.iterrows():
        axes[2].annotate(row['method'], (row['vocab_size'], row['runtime_sec']), fontsize=7)
    axes[2].set_title("Runtime vs Vocabulary")
    axes[2].set_xlabel("Vocabulary size")
    axes[2].set_ylabel("Runtime (sec)")

    plt.tight_layout()
    fig.savefig(output_dir / f"{prefix}_method_comparison.png", dpi=160)
    plt.close(fig)


# Steps: global_cutoff = int((pct/100)*N); motif_global; motif_post = motif_global + minority adds; remove_motifs(to_remove).
# Notebook save cell sets N = len(train+val+test) for global_cutoff (then uses train+val only for n0,n1,counts). We match that.

def apply_global_threshold(total_counts, N: int, pct: float):
    """Motifs with weighted count >= int((pct/100)*N)."""
    global_cutoff = int((pct / 100.0) * N)
    return [m for m, c in total_counts.items() if c >= global_cutoff]


def apply_minority_global(
    data_lookup,
    lookup_obj,
    total_counts,
    N: int,
    pct: float,
    df=None,
    dataset_name: str = None,
    label_col=None,
    is_regression: bool = False,
    is_multilabel: bool = False,
    n0: int = None,
    n1: int = None,
):
    """Global cutoff then add minority motifs (mb_cutoff = (pct/100)*n_minority); remove rest."""
    global_cutoff = int((pct / 100.0) * N)
    all_motifs = list(lookup_obj.get_all_unique_motif())
    motif_global = [m for m, c in total_counts.items() if c >= global_cutoff]
    motif_post = set(motif_global)

    if not is_regression and not is_multilabel and df is not None and label_col is not None:
        counts = {0: Counter(), 1: Counter()}
        if 'group' in df.columns:
            df_tv = df[df['group'].isin(['training', 'valid'])].copy()
        else:
            df_tv = df
        for smiles, node2motif in data_lookup.items():
            label_row = df_tv[df_tv['smiles'] == smiles]
            if label_row.empty:
                continue
            y = int(label_row[label_col[0]].values[0])
            for motif in node2motif.values():
                motif_str = motif[0] if isinstance(motif, tuple) else motif
                length = lookup_obj.motifs_length.get(motif_str, 1)
                counts[y][motif_str] += 1.0 / length
        if n0 is not None and n1 is not None:
            pass
        else:
            n0 = sum(1 for s in data_lookup if not df_tv[df_tv['smiles'] == s].empty and df_tv[df_tv['smiles'] == s][label_col[0]].values[0] == 0)
            n1 = N - n0
        r0, r1 = n0 / N, n1 / N
        minority = 1 if r0 >= IMBALANCE_MARGIN else (0 if r1 >= IMBALANCE_MARGIN else None)
        if minority is not None:
            mb_cutoff = int((pct / 100.0) * (n1 if minority == 1 else n0))
            for m, cnt in counts[minority].items():
                if cnt >= mb_cutoff:
                    motif_post.add(m)

    motif_post = list(motif_post)
    to_remove = [m for m in all_motifs if m not in motif_post]
    lookup_obj.remove_motifs(to_remove)
    motif_list = list(lookup_obj.get_all_unique_motif())
    return motif_list


def apply_global_only(lookup_obj, total_counts, N: int, pct: float):
    """Keep only motifs with count >= int((pct/100)*N). Modifies lookup_obj in place."""
    global_cutoff = int((pct / 100.0) * N)
    all_motifs = list(lookup_obj.get_all_unique_motif())
    motif_global = [m for m, c in total_counts.items() if c >= global_cutoff]
    to_remove = [m for m in all_motifs if m not in motif_global]
    lookup_obj.remove_motifs(to_remove)
    return list(lookup_obj.get_all_unique_motif())


# -----------------------------------------------------------------------------
# Sweep thresholds for plots
# -----------------------------------------------------------------------------

def sweep_thresholds_and_collect(
    dataset_name: str,
    fold: int,
    algorithm: str,
    data_dir: Path,
    use_minority: bool,
    training_data,
    validation_data,
    test_data,
    is_ogbg: bool,
    df=None,
    label_col=None,
):
    """Sweep PERCENT_THRESHOLDS; return list of {threshold_pct, vocab_size, node_cov_*, ...}."""
    data_lookup, test_lookup, lookup_obj = get_lookup_tables(
        training_data, validation_data, test_data, algorithm=algorithm
    )
    # Match notebook: N for cutoff = train+val+test
    N = len(training_data) + len(validation_data) + len(test_data)
    if is_ogbg:
        _reg = dataset_name in OGB_REGRESSION_DATASETS
        _multi = dataset_name in OGB_MULTI_LABEL_DATASETS
    else:
        _reg = dataset_name in REGRESSION_DATASETS
        _multi = dataset_name in MULTI_LABEL_DATASETS
    n0_sweep, n1_sweep = count_labels_trainval(training_data, validation_data) if not _reg and not _multi else (None, None)
    total_counts = compute_total_counts(data_lookup, lookup_obj)
    is_regression = _reg
    is_multilabel = _multi

    results = []
    for pct in PERCENT_THRESHOLDS:
        motif_global = apply_global_threshold(total_counts, N, pct)
        data_cp = deepcopy(data_lookup)
        test_cp = deepcopy(test_lookup)
        simplified_reindex_data(data_cp, motif_global)
        simplified_reindex_data(test_cp, motif_global)
        node_cov_global = compute_node_coverage(data_cp)
        node_cov_global_test = compute_node_coverage(test_cp)

        if use_minority and not is_regression and not is_multilabel and df is not None and label_col is not None and n0_sweep is not None and n1_sweep is not None:
            df_tv = df[df['group'].isin(['training', 'valid'])].copy() if 'group' in df.columns else df
            motif_post = set(motif_global)
            counts = {0: Counter(), 1: Counter()}
            for smiles, node2motif in data_lookup.items():
                label_row = df_tv[df_tv['smiles'] == smiles]
                if label_row.empty:
                    continue
                y = int(label_row[label_col[0]].values[0])
                for motif in node2motif.values():
                    motif_str = motif[0] if isinstance(motif, tuple) else motif
                    length = lookup_obj.motifs_length.get(motif_str, 1)
                    counts[y][motif_str] += 1.0 / length
            n0, n1 = n0_sweep, n1_sweep
            r0, r1 = n0 / N, n1 / N
            minority = 1 if r0 >= IMBALANCE_MARGIN else (0 if r1 >= IMBALANCE_MARGIN else None)
            if minority is not None:
                mb_cutoff = int((pct / 100.0) * (n1 if minority == 1 else n0))
                for m, cnt in counts[minority].items():
                    if cnt >= mb_cutoff:
                        motif_post.add(m)
            motif_list = list(motif_post)
            data_cp2 = deepcopy(data_lookup)
            test_cp2 = deepcopy(test_lookup)
            simplified_reindex_data(data_cp2, motif_list)
            simplified_reindex_data(test_cp2, motif_list)
            node_cov_tv = compute_node_coverage(data_cp2)
            node_cov_test = compute_node_coverage(test_cp2)
            vocab_size = len(motif_list)
        else:
            vocab_size = len(motif_global)
            node_cov_tv = node_cov_global
            node_cov_test = node_cov_global_test

        results.append({
            'dataset': dataset_name,
            'algorithm': algorithm,
            'threshold_pct': pct,
            'vocab_size': vocab_size,
            'vocab_size_global': len(motif_global),
            'node_cov_tv': node_cov_tv,
            'node_cov_test': node_cov_test,
            'node_cov_tv_global': node_cov_global,
            'node_cov_test_global': node_cov_global_test,
        })
    return results


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def save_vocab_and_coverage_plots(results_by_algorithm: dict, output_dir: Path, mode: str):
    """Write vocab and node-coverage vs threshold PNGs (one per algorithm)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except Exception:
        pass

    for alg, results in results_by_algorithm.items():
        if not results:
            continue
        df = pd.DataFrame(results)
        datasets = df['dataset'].unique().tolist()
        palette = plt.cm.tab10(np.linspace(0, 1, max(len(datasets), 1)))
        color_map = dict(zip(datasets, palette))

        fig = plt.figure(figsize=(14, 5))
        gs = GridSpec(1, 2, width_ratios=[1, 1], wspace=0.3, figure=fig)
        ax_cov = fig.add_subplot(gs[0, 0])
        ax_vocab = fig.add_subplot(gs[0, 1], sharex=ax_cov)

        for ds in datasets:
            ds_df = df[df['dataset'] == ds]
            c = color_map[ds]
            ax_cov.plot(ds_df['threshold_pct'], ds_df['node_cov_tv_global'], marker='o', linestyle='-', linewidth=2, color=c, label=f'{ds} (TV)')
            ax_cov.plot(ds_df['threshold_pct'], ds_df['node_cov_test_global'], marker='s', linestyle='--', linewidth=2, color=c, label=f'{ds} (Test)')
            ax_vocab.scatter(ds_df['threshold_pct'], ds_df['vocab_size_global'], marker='^', s=80, color=c, label=ds)

        ax_cov.set_title(f'{alg} — Node Coverage vs Threshold', fontsize=12)
        ax_cov.set_xlabel('Threshold = (X %) × Train+Val Size', fontsize=10)
        ax_cov.set_ylabel('Node Coverage', fontsize=10)
        ax_cov.set_xticks(PERCENT_THRESHOLDS)
        ax_cov.legend(loc='best', fontsize=7)
        ax_vocab.set_title(f'{alg} — Vocabulary Size vs Threshold', fontsize=12)
        ax_vocab.set_xlabel('Threshold = (X %) × Train+Val Size', fontsize=10)
        ax_vocab.set_ylabel('Vocabulary Size', fontsize=10)
        ax_vocab.set_xticks(PERCENT_THRESHOLDS)
        ax_vocab.legend(loc='best', fontsize=7)
        plt.tight_layout()
        suffix = f"{mode}" if mode else "sweep"
        fig.savefig(output_dir / f'{alg}_vocab_and_coverage_vs_threshold_{suffix}.png', dpi=150)
        plt.close(fig)


# -----------------------------------------------------------------------------
# Save artifacts (pickles)
# -----------------------------------------------------------------------------

def write_pickle(data, filepath):
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def save_artifacts(
    dataset_name: str,
    fold: int,
    algorithm: str,
    mode: str,
    data_lookup,
    test_lookup,
    lookup_obj,
    motif_list: list,
    motif_lengths: dict,
    motif_class: dict,
    test_motif_lengths: dict,
    test_motif_class: dict,
    motif_counts: dict,
    graph_motifidx: dict,
    test_graph_motifidx: dict,
    training_data,
    validation_data,
    test_data,
    output_dir: Path,
    date_tag: str,
):
    """Write graph_lookup, motif_list, motif_length, graph_motifidx, masked datasets, etc."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    base = f"{dataset_name}_{algorithm}_fold_{fold}_{date_tag}"
    def _to_list(d):
        if hasattr(d, '__iter__') and not hasattr(d, 'processed_file_names'):
            return list(d)
        try:
            return [d[i] for i in range(len(d))]
        except Exception:
            return list(d)
    artifacts = {
        'graph_lookup': data_lookup,
        'test_graph_lookup': test_lookup,
        'motif_list': motif_list,
        'motif_length': motif_lengths,
        'motif_counts': motif_counts,
        'motif_class': motif_class,
        'graph_motifidx': graph_motifidx,
        'test_graph_motifidx': test_graph_motifidx,
        'test_graph_motif_length': test_motif_lengths,
        'train_dataset_masked': get_masked_graphs_from_list_for_each_motif(_to_list(training_data), data_lookup, motif_lengths),
        'validation_dataset_masked': get_masked_graphs_from_list_for_each_motif(_to_list(validation_data), data_lookup, motif_lengths),
        'test_dataset_masked': get_masked_graphs_from_list_for_each_motif(_to_list(test_data), test_lookup, motif_lengths),
    }
    for name, data in artifacts.items():
        write_pickle(data, output_path / f"{base}_{name}.pickle")
    if hasattr(lookup_obj, 'get_all_possible_motif_without_filter'):
        try:
            ufl, ufc, utl, utc = lookup_obj.get_all_possible_motif_without_filter()
            write_pickle(ufl, output_path / f"{base}_motif_length_unfiltered.pickle")
            write_pickle(ufc, output_path / f"{base}_motif_class_unfiltered.pickle")
            write_pickle(utl, output_path / f"{base}_test_motif_length_unfiltered.pickle")
            write_pickle(utc, output_path / f"{base}_test_motif_class_unfiltered.pickle")
        except Exception:
            pass
    print(f"  Saved artifacts to {output_path} with prefix {base}")


# -----------------------------------------------------------------------------
# Main processing
# -----------------------------------------------------------------------------

def process_single(
    dataset_name: str,
    fold: int,
    algorithm: str,
    mode: str,
    output_dir: str,
    data_dir: Path,
    plot_dir: str,
    run_threshold_sweep: bool,
    return_sweep_results: bool = False,
):
    """Run vocab creation for one (dataset, fold, algorithm, mode). Returns stats dict; if return_sweep_results, (stats, sweep_results)."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    plot_dir = Path(plot_dir)

    t0 = time.perf_counter()
    print(f"\n{'='*70}")
    print(f"  {dataset_name} | fold {fold} | {algorithm} | mode={mode}")
    print(f"{'='*70}")

    training_data, validation_data, test_data, is_ogbg = load_dataset(dataset_name, fold, data_dir)
    print(f"  Train+Val: {len(training_data) + len(validation_data)}  Test: {len(test_data)}")

    # Fragment
    data_lookup, test_lookup, lookup_obj = get_lookup_tables(
        training_data, validation_data, test_data, algorithm=algorithm
    )
    total_counts = compute_total_counts(data_lookup, lookup_obj)
    # Match notebook save cell: N for global_cutoff = len(train+val+test); n0,n1 still from train+val
    N = len(training_data) + len(validation_data) + len(test_data)

    df = None
    label_col = None
    if is_ogbg:
        is_regression = dataset_name in OGB_REGRESSION_DATASETS
        is_multilabel = dataset_name in OGB_MULTI_LABEL_DATASETS
        if not is_regression and not is_multilabel:
            df, label_col = build_ogbg_df(training_data, validation_data)
    else:
        if dataset_name in DATASET_COLUMN:
            label_col = DATASET_COLUMN[dataset_name]
            csv_path = f"datasets/FOLDS/{dataset_name}_{fold}.csv"
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
        is_regression = dataset_name in REGRESSION_DATASETS
        is_multilabel = dataset_name in MULTI_LABEL_DATASETS

    sweep_results = None
    if run_threshold_sweep and mode != 'nofilter':
        results = sweep_thresholds_and_collect(
            dataset_name, fold, algorithm, data_dir,
            use_minority=(mode == 'minority_global'),
            training_data=training_data,
            validation_data=validation_data,
            test_data=test_data,
            is_ogbg=is_ogbg,
            df=df,
            label_col=label_col,
        )
        sweep_results = results
        if not return_sweep_results:
            results_by_alg = {algorithm: results}
            save_vocab_and_coverage_plots(results_by_alg, plot_dir, mode)

    pct = get_chosen_threshold(dataset_name, algorithm)
    date_tag = f"{algorithm}{pct}"
    if mode == 'nofilter':
        trainval_lengths = lookup_obj.get_motif_lengths()
        test_lengths = lookup_obj.get_test_motif_lengths()
        all_lengths = {**trainval_lengths, **test_lengths}
        motif_list = list(all_lengths.keys())
        motif_lengths = all_lengths
        motif_class = {**getattr(lookup_obj, 'motifs_class', {}), **getattr(lookup_obj, 'test_motifs_class', {})}
        test_motif_class = getattr(lookup_obj, 'test_motifs_class', {})
        test_motif_lengths = lookup_obj.get_test_motif_lengths()
        date_tag = f"{algorithm}_nofilter"
    else:
        n0_tv, n1_tv = None, None
        if mode == 'minority_global' and not is_regression and not is_multilabel:
            n0_tv, n1_tv = count_labels_trainval(training_data, validation_data)
        if mode == 'global_only':
            motif_list = apply_global_only(lookup_obj, total_counts, N, pct)
            date_tag = f"{algorithm}{pct}_global_only"
        else:
            motif_list = apply_minority_global(
                data_lookup, lookup_obj, total_counts, N, pct,
                df=df, dataset_name=dataset_name, label_col=label_col,
                is_regression=is_regression, is_multilabel=is_multilabel,
                n0=n0_tv, n1=n1_tv,
            )
            date_tag = f"{algorithm}{pct}_minority_global"
        motif_lengths = lookup_obj.get_motif_lengths()
        motif_class = getattr(lookup_obj, 'motifs_class', {})
        test_motif_class = getattr(lookup_obj, 'test_motifs_class', {})
        test_motif_lengths = lookup_obj.get_test_motif_lengths()

    motif_counts = compute_weighted_motif_counts(data_lookup, motif_lengths)
    full_motif_lengths_tv = getattr(lookup_obj, '_backup_motifs_length', None) or lookup_obj.get_motif_lengths()
    mean_len_all, mean_freq_all = compute_all_motifs_stats_tv(data_lookup, full_motif_lengths_tv)
    if mode == 'nofilter':
        # Match run_dictionary_creation: one length per (graph, unique motif); mean_freq over per-motif-type sums
        mean_len_tv, _, mean_freq_tv, _, _ = compute_per_occurrence_stats(data_lookup, trainval_lengths)
    else:
        lengths_for_mean_tv = None
        mean_len_tv, mean_freq_tv = compute_unique_stats(motif_list, motif_lengths, motif_counts, lengths_for_mean=lengths_for_mean_tv)

    graph_motifidx = simplified_reindex_data(data_lookup, motif_list)
    test_graph_motifidx = simplified_reindex_data(test_lookup, motif_list)

    save_artifacts(
        dataset_name=dataset_name,
        fold=fold,
        algorithm=algorithm,
        mode=mode,
        data_lookup=data_lookup,
        test_lookup=test_lookup,
        lookup_obj=lookup_obj,
        motif_list=motif_list,
        motif_lengths=motif_lengths,
        motif_class=motif_class,
        test_motif_lengths=test_motif_lengths,
        test_motif_class=test_motif_class,
        motif_counts=motif_counts,
        graph_motifidx=graph_motifidx,
        test_graph_motifidx=test_graph_motifidx,
        training_data=training_data,
        validation_data=validation_data,
        test_data=test_data,
        output_dir=output_dir,
        date_tag=date_tag,
    )
    node_cov_tv = compute_node_coverage(data_lookup)
    node_cov_test = compute_node_coverage(test_lookup)
    print(f"  Vocab size: {len(motif_list)}  Node coverage TV: {node_cov_tv:.2%}  Test: {node_cov_test:.2%}")
    freq_div_tv = compute_frequency_diversity_stats(data_lookup, motif_filter=set(motif_list))
    len_dist = compute_length_distribution_stats(motif_lengths)
    chem_profile = compute_fragment_chemistry_profile(motif_list)
    motifs_per_mol_tv_mean, motifs_per_mol_tv_std = compute_motifs_per_molecule(graph_motifidx)
    motifs_per_mol_test_mean, motifs_per_mol_test_std = compute_motifs_per_molecule(test_graph_motifidx)
    test_oov_rate, test_oov_unique = compute_test_oov_stats(test_lookup)
    runtime_sec = float(time.perf_counter() - t0)

    stats = {
        'dataset': dataset_name, 'fold': fold, 'algorithm': algorithm, 'mode': mode,
        'vocab_size': len(motif_list), 'node_cov_tv': node_cov_tv, 'node_cov_test': node_cov_test,
        'mean_length_tv': mean_len_tv, 'mean_freq_tv': mean_freq_tv,
        'mean_length_all': mean_len_all, 'mean_freq_all': mean_freq_all,
        'motifs_per_mol_tv_mean': motifs_per_mol_tv_mean,
        'motifs_per_mol_tv_std': motifs_per_mol_tv_std,
        'motifs_per_mol_test_mean': motifs_per_mol_test_mean,
        'motifs_per_mol_test_std': motifs_per_mol_test_std,
        'test_oov_rate': test_oov_rate,
        'test_oov_unique_count': test_oov_unique,
        'runtime_sec': runtime_sec,
    }
    stats.update(freq_div_tv)
    stats.update(len_dist)
    stats.update(chem_profile)
    if return_sweep_results:
        return stats, sweep_results
    return stats


def process_all_datasets(
    datasets: list,
    fold: int,
    algorithm: str,
    mode: str,
    output_dir: Path,
    data_dir: Path,
    plot_dir: Path,
    sweep_plots: bool,
    csv_path: Path,
):
    """Run process_single for each dataset; write combined stats CSV and optional sweep plots."""
    output_dir = Path(output_dir)
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    stats_rows = []
    sweep_by_algorithm = defaultdict(list)

    for i, dataset_name in enumerate(datasets):
        if 'ogbg' not in dataset_name:
            fold_path = f"datasets/FOLDS/{dataset_name}_{fold}.csv"
            if not os.path.exists(fold_path):
                print(f"  Skip {dataset_name}: fold file not found ({fold_path})")
                continue
        print(f"\n>>> [{i+1}/{len(datasets)}] {dataset_name}")
        try:
            run_sweep = sweep_plots and (mode != 'nofilter')
            out = process_single(
                dataset_name=dataset_name,
                fold=fold,
                algorithm=algorithm,
                mode=mode,
                output_dir=str(output_dir),
                data_dir=data_dir,
                plot_dir=str(plot_dir),
                run_threshold_sweep=run_sweep,
                return_sweep_results=run_sweep,
            )
            if run_sweep and isinstance(out, tuple):
                stats, sweep_results = out
                stats_rows.append(stats)
                for r in sweep_results:
                    sweep_by_algorithm[algorithm].append(r)
            else:
                stats_rows.append(out)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    if stats_rows:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df_out = pd.DataFrame(stats_rows)
        cols = ['dataset', 'fold', 'algorithm', 'mode', 'vocab_size',
                'mean_length_tv', 'mean_freq_tv', 'mean_length_all', 'mean_freq_all',
                'node_cov_tv', 'node_cov_test',
                'motifs_per_mol_tv_mean', 'motifs_per_mol_tv_std',
                'motifs_per_mol_test_mean', 'motifs_per_mol_test_std',
                'test_oov_rate', 'test_oov_unique_count',
                'motif_unique_used', 'motif_singleton_ratio',
                'motif_entropy', 'motif_entropy_norm', 'motif_top20_dominance',
                'motifs_for_95pct_mass', 'motifs_for_95pct_mass_ratio',
                'frag_len_mean', 'frag_len_median', 'frag_len_p90', 'frag_len_max',
                'frag_tiny_frac_lt3', 'frag_oversized_frac_gt12',
                'frag_ring_frac', 'frag_fused_ring_frac', 'frag_hetero_frac',
                'frag_nitrogen_frac', 'frag_invalid_smiles_frac',
                'runtime_sec']
        cols = [c for c in cols if c in df_out.columns]
        df_out[cols].to_csv(csv_path, index=False)
        print(f"\n  Saved stats CSV: {csv_path}")

    if sweep_by_algorithm:
        save_vocab_and_coverage_plots(dict(sweep_by_algorithm), plot_dir, mode)
        print(f"  Saved combined plots (all datasets) to {plot_dir}")


def create_folds_if_missing():
    """Create datasets/FOLDS/*.csv from datasets/_{name}.csv if missing."""
    os.makedirs("datasets/FOLDS", exist_ok=True)
    created = []
    for dataset_name in DATASET_COLUMN.keys():
        for fold in range(5):
            fold_path = f"datasets/FOLDS/{dataset_name}_{fold}.csv"
            if os.path.exists(fold_path):
                continue
            orig_path = f"datasets/_{dataset_name}.csv"
            if not os.path.exists(orig_path):
                continue
            df = pd.read_csv(orig_path)
            df = df.sample(frac=1, random_state=fold).reset_index(drop=True)
            n = len(df)
            train_end = int(0.8 * n)
            valid_end = train_end + int(0.1 * n)
            df['group'] = (
                ['training'] * train_end +
                ['valid'] * (valid_end - train_end) +
                ['test'] * (n - valid_end)
            )
            df = df.sample(frac=1, random_state=fold).reset_index(drop=True)
            df.to_csv(fold_path, index=False)
            created.append(fold_path)
    return created


def main():
    parser = argparse.ArgumentParser(description='Create motif vocabulary with optional filtering')
    parser.add_argument('--dataset', type=str, default=None, help='Dataset name (e.g. Mutagenicity, ogbg_molbbbp)')
    parser.add_argument('--fold', type=int, default=0, help='Fold index (0-4 for CSV; 0 for ogbg)')
    parser.add_argument('--algorithm', type=str, choices=['BRICS', 'RBRICS'], default='RBRICS')
    parser.add_argument('--mode', type=str, choices=['nofilter', 'global_only', 'minority_global'], default='nofilter',
                        help='nofilter | global_only | minority_global')
    parser.add_argument('--output-dir', type=str, default='DICTIONARY_CREATE/FOLDS')
    parser.add_argument('--plot-dir', type=str, default='plots')
    parser.add_argument('--data-dir', type=str, default='.', help='Data root (for ogbg: path to OGB download)')
    parser.add_argument('--sweep-plots', action='store_true', help='Sweep thresholds and save vocab/coverage plots')
    parser.add_argument('--run-all-six', action='store_true',
                        help='Run all 6 configs: BRICS/RBRICS × nofilter, global_only, minority_global')
    parser.add_argument('--all-datasets', action='store_true',
                        help='Run for all datasets (CSV + ogbg if --include-ogbg); one combined plot and one CSV per mode')
    parser.add_argument('--all-modes', action='store_true',
                        help='Run for all modes (nofilter, global_only, minority_global); artifacts go under output_dir/<mode>/ and plot_dir/<mode>/')
    parser.add_argument('--all-folds', action='store_true',
                        help='Run for all folds 0,1,2,3,4 (CSV datasets only; ogbg uses fold 0 for naming)')
    parser.add_argument('--include-ogbg', action='store_true', help='With --all-datasets, include ogbg_* datasets (requires --data-dir)')
    parser.add_argument('--stats-csv', type=str, default=None,
                        help='Path for stats CSV (default: plot_dir/vocab_stats_<algorithm>_<mode>.csv)')
    parser.add_argument('--create-folds', action='store_true', help='Create datasets/FOLDS CSVs from datasets/_{name}.csv then exit')
    args = parser.parse_args()

    if args.create_folds:
        created = create_folds_if_missing()
        print(f"Created {len(created)} fold files." if created else "All folds exist.")
        return

    if not args.dataset and not args.all_datasets:
        parser.error("--dataset or --all-datasets is required (or use --create-folds)")

    data_dir = Path(args.data_dir)
    base_output_dir = Path(args.output_dir)
    base_plot_dir = Path(args.plot_dir)

    # ---- All datasets, optionally all modes and/or all folds ----
    if args.all_datasets:
        datasets = list(ALL_DATASETS_CSV)
        if args.include_ogbg:
            if not OGB_AVAILABLE:
                print("Warning: --include-ogbg set but 'ogb' not installed; skipping ogbg datasets.")
            else:
                datasets = datasets + OGBG_DATASETS
        modes = MODES if args.all_modes else [args.mode]
        folds = FOLDS if args.all_folds else [args.fold]
        for mode in modes:
            if args.all_modes:
                out_dir = base_output_dir / mode
                plot_dir = base_plot_dir / mode
            else:
                out_dir = base_output_dir
                plot_dir = base_plot_dir
            for fold in folds:
                csv_path = args.stats_csv
                if csv_path is None:
                    if args.all_folds:
                        csv_path = plot_dir / f"vocab_stats_{args.algorithm}_{mode}_fold{fold}.csv"
                    else:
                        csv_path = plot_dir / f"vocab_stats_{args.algorithm}_{mode}.csv"
                else:
                    csv_path = Path(csv_path)
                    if args.all_modes:
                        csv_path = csv_path.parent / f"{csv_path.stem}_{mode}{csv_path.suffix}"
                    if args.all_folds:
                        csv_path = csv_path.parent / f"{csv_path.stem}_fold{fold}{csv_path.suffix}"
                print(f"\n{'='*70}\n  MODE: {mode}  FOLD: {fold}  (artifacts -> {out_dir})\n{'='*70}")
                process_all_datasets(
                    datasets=datasets,
                    fold=fold,
                    algorithm=args.algorithm,
                    mode=mode,
                    output_dir=out_dir,
                    data_dir=data_dir,
                    plot_dir=plot_dir,
                    sweep_plots=args.sweep_plots,
                    csv_path=Path(csv_path),
                )
        return

    if args.dataset and 'ogbg' in args.dataset and not OGB_AVAILABLE:
        print("ERROR: ogbg dataset requested but 'ogb' package not installed.")
        sys.exit(1)

    # ---- Single dataset: run-all-six or all-modes or all-folds or single run ----
    folds_single = FOLDS if args.all_folds else [args.fold]
    if args.run_all_six:
        configs = [
            ('BRICS', 'nofilter'),
            ('RBRICS', 'nofilter'),
            ('BRICS', 'minority_global'),
            ('RBRICS', 'minority_global'),
            ('BRICS', 'global_only'),
            ('RBRICS', 'global_only'),
        ]
        for fold in folds_single:
            fold_stats = []
            for i, (alg, mode) in enumerate(configs):
                out_dir = (base_output_dir / mode) if args.all_modes else base_output_dir
                p_dir = (base_plot_dir / mode) if args.all_modes else base_plot_dir
                print(f"\n>>> Run {i+1}/6: {alg} {mode}  fold={fold}")
                stats = process_single(
                    dataset_name=args.dataset,
                    fold=fold,
                    algorithm=alg,
                    mode=mode,
                    output_dir=str(out_dir),
                    data_dir=data_dir,
                    plot_dir=str(p_dir),
                    run_threshold_sweep=args.sweep_plots and (mode == 'minority_global'),
                )
                fold_stats.append(stats)
            save_method_comparison(
                stats_rows=fold_stats,
                output_dir=base_plot_dir,
                prefix=f"{args.dataset}_fold{fold}_run_all_six",
            )
        return

    if args.all_modes:
        all_mode_stats = []
        for mode in MODES:
            out_dir = base_output_dir / mode
            p_dir = base_plot_dir / mode
            for fold in folds_single:
                print(f"\n>>> Mode: {mode}  fold: {fold}")
                stats = process_single(
                    dataset_name=args.dataset,
                    fold=fold,
                    algorithm=args.algorithm,
                    mode=mode,
                    output_dir=str(out_dir),
                    data_dir=data_dir,
                    plot_dir=str(p_dir),
                    run_threshold_sweep=args.sweep_plots and (mode != 'nofilter'),
                )
                all_mode_stats.append(stats)
        save_method_comparison(
            stats_rows=all_mode_stats,
            output_dir=base_plot_dir,
            prefix=f"{args.dataset}_{args.algorithm}_all_modes",
        )
        return

    for fold in folds_single:
        if args.all_folds:
            print(f"\n>>> Fold: {fold}")
        process_single(
            dataset_name=args.dataset,
            fold=fold,
            algorithm=args.algorithm,
            mode=args.mode,
            output_dir=str(base_output_dir),
            data_dir=data_dir,
            plot_dir=str(base_plot_dir),
            run_threshold_sweep=args.sweep_plots,
        )


if __name__ == "__main__":
    main()

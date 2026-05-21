#!/usr/bin/env python3
"""
run_dictionary_creation.py
==========================
Script to create motif vocabulary dictionary files WITHOUT filtering.

Uses the ORIGINAL DataLoader.py and Utils_vocab.py for consistency with the notebook.

Usage:
    python run_dictionary_creation.py --dataset Mutagenicity --fold 0 --algorithm RBRICS
    python run_dictionary_creation.py --dataset BBBP --algorithm BRICS
    python run_dictionary_creation.py --algorithm RBRICS
    python run_dictionary_creation.py --create-folds
"""

import os
import sys
import pickle
import argparse
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

# Use ORIGINAL project imports for consistency with notebook
import CONSTANTS
from DataLoader import MolDataset
from Utils.Utils_vocab import get_lookup_tables, compute_node_coverage
from Utils.Utils_Train import get_masked_graphs_from_list_for_each_motif

# Constants from project
DATASET_COLUMN = CONSTANTS.DATASET_COLUMN
DATASET_TYPE = CONSTANTS.DATASET_TYPE


# =============================================================================
# STATISTICS FUNCTIONS (unique to this script)
# =============================================================================

def create_motif_indices(data_lookup, motif_list):
    """Create mapping from graph SMILES to set of motif indices (NO FILTERING)."""
    motif_to_idx = {motif: idx for idx, motif in enumerate(motif_list)}
    graph_to_motifs = defaultdict(set)

    for graph_str, node2motif in data_lookup.items():
        for node_id, motif_str in list(node2motif.items()):
            motif_idx = motif_to_idx.get(motif_str)
            data_lookup[graph_str][node_id] = (motif_str, motif_idx)
            if motif_idx is not None:
                graph_to_motifs[graph_str].add(motif_idx)

    return dict(graph_to_motifs)


def create_test_motif_indices(test_lookup, motif_list):
    """Create mapping for test data. Test motifs not in train vocab get None."""
    motif_to_idx = {motif: idx for idx, motif in enumerate(motif_list)}
    graph_to_motifs = defaultdict(set)

    for graph_str, node2motif in test_lookup.items():
        for node_id, motif_str in list(node2motif.items()):
            motif_idx = motif_to_idx.get(motif_str, None)
            test_lookup[graph_str][node_id] = (motif_str, motif_idx)
            if motif_idx is not None:
                graph_to_motifs[graph_str].add(motif_idx)

    return dict(graph_to_motifs)


def compute_weighted_motif_counts(data_lookup, motif_lengths):
    """Compute weighted motif counts (count += 1.0 / motif_length) per node."""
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


def compute_per_occurrence_stats(data_lookup, motif_lengths):
    """
    Compute statistics using per-occurrence weighting (matches notebook's "All Motifs").
    
    Returns:
        mean_length, std_length, mean_freq, std_freq, n_occurrences
    """
    all_lengths = []
    motif_freq_sum = Counter()

    for graph_str, node2motif in data_lookup.items():
        # Count 1/length for EACH NODE that has the motif (matches notebook)
        motif_counts_local = Counter()
        for node_id, motif_str in node2motif.items():
            if isinstance(motif_str, tuple):
                motif_str = motif_str[0]
            length = motif_lengths.get(motif_str, 1)
            motif_counts_local[motif_str] += 1.0 / length
        
        # For length: one entry per unique motif in this graph
        for motif_str in motif_counts_local.keys():
            length = motif_lengths.get(motif_str, 1)
            all_lengths.append(length)
        
        # For frequency: add local counts to global sum
        for motif_str, local_freq in motif_counts_local.items():
            motif_freq_sum[motif_str] += local_freq

    # Length stats
    if all_lengths:
        mean_length = np.mean(all_lengths)
        std_length = np.std(all_lengths, ddof=0)
    else:
        mean_length, std_length = 0.0, 0.0

    # Frequency stats (matches notebook's groupby.sum().mean())
    freq_values = list(motif_freq_sum.values())
    if freq_values:
        mean_freq = np.mean(freq_values)
        std_freq = np.std(freq_values, ddof=0)
    else:
        mean_freq, std_freq = 0.0, 0.0

    return mean_length, std_length, mean_freq, std_freq, len(all_lengths)


def write_pickle(data, filepath):
    """Save data as pickle file."""
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


# =============================================================================
# MAIN PROCESSING FUNCTIONS
# =============================================================================

def process_single(dataset_name: str, fold: int, algorithm: str, output_dir: str):
    """Process a single dataset/fold combination without filtering."""
    print(f"\n{'='*70}")
    print(f"  Processing: {dataset_name} | Fold: {fold} | Algorithm: {algorithm}")
    print(f"  Mode: NO FILTERING (all motifs preserved)")
    print(f"{'='*70}")


    label_col = DATASET_COLUMN[dataset_name]
    csv_path = f"datasets/FOLDS/{dataset_name}_{fold}.csv"


    if not os.path.exists(csv_path):
        print(f"  ERROR: File not found: {csv_path}")
        return None


    # Load datasets using ORIGINAL DataLoader
    print("\n  [1/6] Loading datasets...")
    training_data = MolDataset(root=".", split='training', csv_file=csv_path, label_col=label_col)
    validation_data = MolDataset(root=".", split='valid', csv_file=csv_path, label_col=label_col)
    test_data = MolDataset(root=".", split='test', csv_file=csv_path, label_col=label_col)


    print(f"        Train: {len(training_data)} | Val: {len(validation_data)} | Test: {len(test_data)}")


    # Fragment molecules using ORIGINAL get_lookup_tables
    print(f"\n  [2/6] Fragmenting molecules with {algorithm}...")
    data_lookup, test_lookup, lookup_obj = get_lookup_tables(
       training_data, validation_data, test_data, algorithm=algorithm
    )


    # Get vocabulary (NO FILTERING) - separate train/val and test
    trainval_motif_lengths = lookup_obj.get_motif_lengths()
    trainval_motif_class = dict(lookup_obj.motifs_class)
    test_only_motif_lengths = lookup_obj.get_test_motif_lengths()
    test_only_motif_class = dict(lookup_obj.test_motifs_class)


    # Combine ALL motifs (train/val + test) into unified vocabulary
    # This ensures NO unknown motifs and NO unmapped nodes
    all_motif_lengths = {**trainval_motif_lengths, **test_only_motif_lengths}
    all_motif_class = {**trainval_motif_class, **test_only_motif_class}
    motif_list = list(all_motif_lengths.keys())


    print(f"        Train/Val motifs: {len(trainval_motif_lengths)} | Test-only motifs: {len(test_only_motif_lengths)}")
    print(f"        Combined vocabulary size: {len(motif_list)} unique motifs")


    # Compute statistics (using combined vocabulary)
    print(f"\n  [3/6] Computing statistics...")
    motif_counts = compute_weighted_motif_counts(data_lookup, all_motif_lengths)


    # Create index mappings
    print(f"\n  [4/6] Creating index mappings...")
    graph_motifidx = create_motif_indices(data_lookup, motif_list)
    test_graph_motifidx = create_test_motif_indices(test_lookup, motif_list)


    # Coverage
    node_cov_tv = compute_node_coverage(data_lookup)
    node_cov_test = compute_node_coverage(test_lookup)
    
    # Validate: check for any motifs in lookup dicts that aren't in all_motif_lengths
    missing_motifs_trainval = set()
    none_idx_trainval = set()
    for graph_str, node2motif in data_lookup.items():
        for node_id, (motif_str, motif_idx) in node2motif.items():
            if motif_str not in all_motif_lengths:
                missing_motifs_trainval.add(motif_str)
            if motif_idx is None:
                none_idx_trainval.add(motif_str)
    
    missing_motifs_test = set()
    none_idx_test = set()
    for graph_str, node2motif in test_lookup.items():
        for node_id, (motif_str, motif_idx) in node2motif.items():
            if motif_str not in all_motif_lengths:
                missing_motifs_test.add(motif_str)
            if motif_idx is None:
                none_idx_test.add(motif_str)
    
    print(f"\n        === VALIDATION SUMMARY ===")
    print(f"        Motifs NOT in all_motif_lengths:")
    print(f"          Train/Val: {len(missing_motifs_trainval)} | Test: {len(missing_motifs_test)}")
    print(f"        Motifs with None index (not in motif_list):")
    print(f"          Train/Val: {len(none_idx_trainval)} | Test: {len(none_idx_test)}")
    
    if missing_motifs_trainval:
        print(f"        Examples missing (train/val): {list(missing_motifs_trainval)[:5]}")
    if missing_motifs_test:
        print(f"        Examples missing (test): {list(missing_motifs_test)[:5]}")
    if none_idx_trainval:
        print(f"        Examples None idx (train/val): {list(none_idx_trainval)[:5]}")
    if none_idx_test:
        print(f"        Examples None idx (test): {list(none_idx_test)[:5]}")
    
    # Check: are all motifs from self.data in self.motifs_length?
    print(f"\n        === VOCABULARY CHECK ===")
    print(f"        all_motif_lengths has {len(all_motif_lengths)} motifs")
    print(f"        trainval_motif_lengths has {len(trainval_motif_lengths)} motifs")
    print(f"        test_only_motif_lengths has {len(test_only_motif_lengths)} motifs")
    
    input()


    # Generate masked data for each split (using combined vocabulary - no unknown motifs)
    print(f"\n  [5/6] Generating masked data...")
    train_mask_data = get_masked_graphs_from_list_for_each_motif(training_data, data_lookup, all_motif_lengths)
    val_mask_data = get_masked_graphs_from_list_for_each_motif(validation_data, data_lookup, all_motif_lengths)
    test_mask_data = get_masked_graphs_from_list_for_each_motif(test_data, test_lookup, all_motif_lengths)
    print(f"        Train masked: {len(train_mask_data)} motifs | Val masked: {len(val_mask_data)} motifs | Test masked: {len(test_mask_data)} motifs")


    # Save artifacts
    print(f"\n  [6/6] Saving artifacts...")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)


    prefix = f"{dataset_name}_{algorithm}_fold_{fold}_nofilter"


    artifacts = {
       'graph_lookup': data_lookup,
       'test_graph_lookup': test_lookup,
       'motif_list': motif_list,  # Combined vocabulary (train/val + test)
       'motif_length': all_motif_lengths,  # Combined lengths (train/val + test)
       'motif_counts': motif_counts,
       'motif_class': all_motif_class,  # Combined classes (train/val + test)
       'graph_motifidx': graph_motifidx,
       'test_graph_motifidx': test_graph_motifidx,
       'trainval_motif_length': trainval_motif_lengths,  # Original train/val only
       'trainval_motif_class': trainval_motif_class,  # Original train/val only
       'test_only_motif_length': test_only_motif_lengths,  # Test-only motifs
       'test_only_motif_class': test_only_motif_class,  # Test-only motifs
       'train_dataset_masked': train_mask_data,
       'validation_dataset_masked': val_mask_data,
       'test_dataset_masked': test_mask_data,
    }


    for name, data in artifacts.items():
        filepath = output_path / f"{prefix}_{name}.pickle"
        write_pickle(data, filepath)
        print(f"        Saved: {filepath.name}")


    # Compute statistics - BOTH methods, BOTH scopes
    lengths = list(all_motif_lengths.values())
    freqs = list(motif_counts.values())
    mean_len_unique = np.mean(lengths) if lengths else 0.0
    std_len_unique = np.std(lengths, ddof=0) if lengths else 0.0
    mean_freq_unique = np.mean(freqs) if freqs else 0.0
    std_freq_unique = np.std(freqs, ddof=0) if freqs else 0.0


    # Per-occurrence - Train+Val only
    mean_len_occur_tv, std_len_occur_tv, mean_freq_occur_tv, std_freq_occur_tv, n_occur_tv = \
       compute_per_occurrence_stats(data_lookup, trainval_motif_lengths)


    # Per-occurrence - ALL graphs (Train+Val+Test) using combined vocabulary
    combined_lookup = {**data_lookup}
    for graph_str, node2motif in test_lookup.items():
        combined_lookup[graph_str] = node2motif

    mean_len_occur_all, std_len_occur_all, mean_freq_occur_all, std_freq_occur_all, n_occur_all = \
       compute_per_occurrence_stats(combined_lookup, all_motif_lengths)


    print(f"\n  {'='*80}")
    print(f"  SUMMARY STATISTICS")
    print(f"  {'='*80}")
    print(f"    Vocabulary Size:      {len(motif_list)}")
    print(f"    Train/Val Graphs:     {len(data_lookup)}")
    print(f"    Test Graphs:          {len(test_lookup)}")
    print(f"    Total Graphs:         {len(data_lookup) + len(test_lookup)}")
    print(f"    Occurrences (TV):     {n_occur_tv} (graph-motif pairs)")
    print(f"    Occurrences (All):    {n_occur_all} (graph-motif pairs)")
    print(f"    Node Coverage (TV):   {node_cov_tv:.2f}%")
    print(f"    Node Coverage (Test): {node_cov_test:.2f}%")
    print(f"  {'-'*80}")
    print(f"    PER-UNIQUE-MOTIF STATISTICS (Combined vocab - Train+Val+Test):")
    print(f"    {'Metric':<20} {'Value':<20}")
    print(f"    {'-'*40}")
    print(f"    {'Mean Length':<20} {mean_len_unique:.3f} +/- {std_len_unique:.3f}")
    print(f"    {'Mean Frequency':<20} {mean_freq_unique:.3f} +/- {std_freq_unique:.3f}")
    print(f"  {'-'*80}")
    print(f"    PER-OCCURRENCE STATISTICS (matches notebook 'All Motifs'):")
    print(f"    {'Metric':<20} {'Train+Val Only':<25} {'Train+Val+Test':<25}")
    print(f"    {'-'*70}")
    print(f"    {'Mean Length':<20} {mean_len_occur_tv:<25.3f} {mean_len_occur_all:<25.3f}")
    print(f"    {'Std Length':<20} {std_len_occur_tv:<25.3f} {std_len_occur_all:<25.3f}")
    print(f"    {'Mean Frequency':<20} {mean_freq_occur_tv:<25.3f} {mean_freq_occur_all:<25.3f}")
    print(f"    {'Std Frequency':<20} {std_freq_occur_tv:<25.3f} {std_freq_occur_all:<25.3f}")
    print(f"  {'='*80}")


    return {
       'dataset': dataset_name,
       'fold': fold,
       'algorithm': algorithm,
       'vocab_size': len(motif_list),
       'n_graphs_tv': len(data_lookup),
       'n_graphs_test': len(test_lookup),
       'mean_length_unique': mean_len_unique,
       'mean_freq_unique': mean_freq_unique,
       'mean_length_occur_tv': mean_len_occur_tv,
       'mean_freq_occur_tv': mean_freq_occur_tv,
       'mean_length_occur_all': mean_len_occur_all,
       'mean_freq_occur_all': mean_freq_occur_all,
       'node_coverage_tv': node_cov_tv,
       'node_coverage_test': node_cov_test,
    }



def process_all(algorithm: str, output_dir: str, datasets=None, folds=None):
    """Process multiple datasets and folds."""
    if datasets is None:
        datasets = list(DATASET_COLUMN.keys())
    if folds is None:
        folds = list(range(5))

    results = []
    total = len(datasets) * len(folds)
    current = 0

    print("\n" + "="*70)
    print("  DICTIONARY CREATION - NO FILTERING")
    print("="*70)
    print(f"  Algorithm: {algorithm}")
    print(f"  Datasets:  {datasets}")
    print(f"  Folds:     {folds}")
    print(f"  Output:    {output_dir}")
    print("="*70)

    for dataset_name in datasets:
        for fold in folds:
            current += 1
            print(f"\n[{current}/{total}]")
            try:
                result = process_single(dataset_name, fold, algorithm, output_dir)
                if result:
                    results.append(result)
            except Exception as e:
                print(f"  ERROR: {e}")
                import traceback
                traceback.print_exc()

    # Final summary
    print("\n" + "="*70)
    print("  FINAL SUMMARY")
    print("="*70)

    if results:
        print(f"\n  {'Dataset':<16} {'Fold':<5} {'Vocab':<7} {'Len(TV)':<9} {'Len(All)':<9} {'Freq(TV)':<10} {'Freq(All)':<10}")
        print(f"  {'-'*75}")
        print(f"  TV=Train+Val, All=Train+Val+Test (Per-Occurrence stats)")
        print(f"  {'-'*75}")
        for r in results:
            print(f"  {r['dataset']:<16} {r['fold']:<5} {r['vocab_size']:<7} "
                  f"{r['mean_length_occur_tv']:<9.2f} {r['mean_length_occur_all']:<9.2f} "
                  f"{r['mean_freq_occur_tv']:<10.2f} {r['mean_freq_occur_all']:<10.2f}")

        # Aggregate
        print(f"\n  Aggregate across all runs (Per-Occurrence):")
        print(f"  {'Metric':<20} {'Train+Val Only':<25} {'Train+Val+Test':<25}")
        print(f"  {'-'*70}")
        all_len_tv = [r['mean_length_occur_tv'] for r in results]
        all_len_all = [r['mean_length_occur_all'] for r in results]
        all_freq_tv = [r['mean_freq_occur_tv'] for r in results]
        all_freq_all = [r['mean_freq_occur_all'] for r in results]
        print(f"  {'Mean Length':<20} {np.mean(all_len_tv):.3f} +/- {np.std(all_len_tv):.3f}{'':>6} {np.mean(all_len_all):.3f} +/- {np.std(all_len_all):.3f}")
        print(f"  {'Mean Frequency':<20} {np.mean(all_freq_tv):.3f} +/- {np.std(all_freq_tv):.3f}{'':>6} {np.mean(all_freq_all):.3f} +/- {np.std(all_freq_all):.3f}")

    print(f"\n  Processed: {len(results)}/{total}")
    print("="*70)

    return results


def create_folds_if_missing():
    """Create fold CSV files if they don't exist."""
    os.makedirs("datasets/FOLDS", exist_ok=True)
    created = []

    for dataset_name in DATASET_COLUMN.keys():
        for fold in range(5):
            fold_path = f"datasets/FOLDS/{dataset_name}_{fold}.csv"
            if os.path.exists(fold_path):
                continue

            orig_path = f"datasets/_{dataset_name}.csv"
            if not os.path.exists(orig_path):
                print(f"  Warning: Source not found: {orig_path}")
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
            print(f"  Created: {fold_path}")

    return created


def main():
    parser = argparse.ArgumentParser(
        description='Create motif vocabulary dictionaries WITHOUT filtering',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_dictionary_creation.py --dataset Mutagenicity --fold 0 --algorithm RBRICS
  python run_dictionary_creation.py --dataset BBBP --algorithm BRICS
  python run_dictionary_creation.py --algorithm RBRICS
  python run_dictionary_creation.py --create-folds
        """
    )

    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(DATASET_COLUMN.keys()),
                        help='Dataset name (processes all if not specified)')
    parser.add_argument('--fold', type=int, default=None, choices=[0, 1, 2, 3, 4],
                        help='Fold number (processes all folds if not specified)')
    parser.add_argument('--algorithm', type=str, choices=['BRICS', 'RBRICS', 'MGSSL'],
                        default='RBRICS', help='Fragmentation algorithm (default: RBRICS)')
    parser.add_argument('--output-dir', type=str, default='DICTIONARY_NOFILTER/FOLDS',
                        help='Output directory (default: DICTIONARY_NOFILTER/FOLDS)')
    parser.add_argument('--create-folds', action='store_true',
                        help='Create fold CSV files if missing, then exit')

    args = parser.parse_args()

    if args.create_folds:
        print("\nCreating fold splits...")
        created = create_folds_if_missing()
        print(f"\nCreated {len(created)} fold files." if created else "\nAll folds exist.")
        return

    datasets = [args.dataset] if args.dataset else None
    folds = [args.fold] if args.fold is not None else None

    if args.dataset and args.fold is not None:
        process_single(args.dataset, args.fold, args.algorithm, args.output_dir)
    else:
        process_all(args.algorithm, args.output_dir, datasets=datasets, folds=folds)


if __name__ == "__main__":
    main()

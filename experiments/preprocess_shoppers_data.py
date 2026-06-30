"""
Preprocess the Online Shoppers Intention dataset.

Source: UCI ML Repository
https://archive.ics.uci.edu/ml/datasets/Online+Shoppers+Purchasing+Intention+Dataset

Continuous features (d_cont=10):
    Administrative, Administrative_Duration,
    Informational, Informational_Duration,
    ProductRelated, ProductRelated_Duration,
    BounceRates, ExitRates, PageValues, SpecialDay

Categorical features (d_cat=8):
    Month (K=10), OperatingSystems (K=8), Browser (K=13),
    Region (K=9), TrafficType (K=20), VisitorType (K=3),
    Weekend (K=2), Revenue (K=2)

No missing values.

Target for embedding t-SNE colouring: Revenue (last categorical, index -1)

Output:
    data/real/shoppers.npz
    data/real/shoppers_metadata.json
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path


CONTINUOUS_COLS = [
    'Administrative', 'Administrative_Duration',
    'Informational', 'Informational_Duration',
    'ProductRelated', 'ProductRelated_Duration',
    'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay',
]

CATEGORICAL_COLS = [
    'Month', 'OperatingSystems', 'Browser',
    'Region', 'TrafficType', 'VisitorType',
    'Weekend', 'Revenue',
]


def preprocess(input_path: str, output_dir: str):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f'Loading: {input_path}')
    df = pd.read_csv(input_path)
    print(f'Raw shape: {df.shape}')

    assert df.isnull().sum().sum() == 0, 'Unexpected missing values'

    # ---- Continuous features ----
    X_cont = df[CONTINUOUS_COLS].values.astype(np.float32)
    print(f'\nContinuous features ({len(CONTINUOUS_COLS)}): {CONTINUOUS_COLS}')
    for j, col in enumerate(CONTINUOUS_COLS):
        print(f'  {col}: min={X_cont[:, j].min():.2f}  '
              f'max={X_cont[:, j].max():.2f}  '
              f'mean={X_cont[:, j].mean():.2f}')

    # ---- Categorical features ----
    X_cat  = np.zeros((len(df), len(CATEGORICAL_COLS)), dtype=np.int32)
    K_list = []

    print(f'\nCategorical features ({len(CATEGORICAL_COLS)}):')
    for j, col in enumerate(CATEGORICAL_COLS):
        vals        = df[col].values
        unique_vals = sorted(df[col].unique(), key=str)
        mapping     = {v: i for i, v in enumerate(unique_vals)}
        X_cat[:, j] = np.array([mapping[v] for v in vals])
        K           = len(unique_vals)
        K_list.append(K)
        print(f'  {col}: K={K}  values={unique_vals[:6]}'
              f'{"..." if len(unique_vals) > 6 else ""}  -> 0..{K-1}')

    # ---- Save ----
    npz_path = output_dir / 'shoppers.npz'
    np.savez(
        npz_path,
        X_cont = X_cont,
        X_cat  = X_cat,
        K_list = np.array(K_list),
    )
    print(f'\nSaved: {npz_path}')
    print(f'  X_cont shape : {X_cont.shape}')
    print(f'  X_cat shape  : {X_cat.shape}')
    print(f'  K_list       : {K_list}')

    # ---- Metadata ----
    cont_col_idx   = list(range(len(CONTINUOUS_COLS)))
    cat_col_idx    = list(range(len(CONTINUOUS_COLS),
                                len(CONTINUOUS_COLS) + len(CATEGORICAL_COLS)))
    target_col_idx = [len(CONTINUOUS_COLS) + len(CATEGORICAL_COLS) - 1]

    metadata = {
        'dataset':             'Online Shoppers Intention',
        'n_samples':           int(len(df)),
        'd_cont':              len(CONTINUOUS_COLS),
        'd_cat':               len(CATEGORICAL_COLS),
        'K_list':              K_list,
        'continuous_features': CONTINUOUS_COLS,
        'categorical_features': CATEGORICAL_COLS,
        'target_col':          'Revenue',
        'target_cat_col_idx':  -1,
        'cont_col_idx':        cont_col_idx,
        'cat_col_idx':         cat_col_idx,
        'target_col_idx':      target_col_idx,
        'notes':               (
            'Administrative, Informational, ProductRelated treated as continuous '
            '(integer page counts). Revenue is the purchase target (last categorical).'
        ),
    }

    meta_path = output_dir / 'shoppers_metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f'Saved: {meta_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess Online Shoppers Intention dataset'
    )
    parser.add_argument('--input',      default='data/raw/online_shoppers_intention.csv')
    parser.add_argument('--output-dir', default='data/real')
    args = parser.parse_args()
    preprocess(args.input, args.output_dir)


if __name__ == '__main__':
    main()

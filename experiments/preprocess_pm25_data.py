"""
Preprocess the Beijing PM2.5 dataset (PRSA_data_2010_1_1-2014_12_31.csv).

Source: UCI ML Repository — Beijing PM2.5 Data
https://archive.ics.uci.edu/ml/datasets/Beijing+PM2.5+Data

Continuous features (d_cont=7):
    pm2.5, DEWP, TEMP, PRES, Iws, Is, Ir

Categorical features (d_cat=5):
    year (K=5), month (K=12), day (K=31), hour (K=24), cbwd (K=4)

Missing values: 2067 rows with missing pm2.5 — dropped.
Drop: No (row index column).

Target for embedding t-SNE colouring: cbwd (wind direction, last categorical)

Output:
    data/real/pm25.npz
    data/real/pm25_metadata.json
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path


CONTINUOUS_COLS  = ['pm2.5', 'DEWP', 'TEMP', 'PRES', 'Iws', 'Is', 'Ir']
CATEGORICAL_COLS = ['year', 'month', 'day', 'hour', 'cbwd']


def preprocess(input_path: str, output_dir: str):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f'Loading: {input_path}')
    df = pd.read_csv(input_path)
    print(f'Raw shape: {df.shape}')

    # Drop row index column
    df = df.drop(columns=['No'])

    # Drop rows with missing pm2.5
    n_before = len(df)
    df = df.dropna(subset=['pm2.5']).reset_index(drop=True)
    n_after  = len(df)
    print(f'Dropped {n_before - n_after} rows with missing pm2.5 '
          f'({n_before} -> {n_after})')

    assert df.isnull().sum().sum() == 0, 'Unexpected remaining missing values'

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
        unique_vals = sorted(df[col].unique())
        mapping     = {v: i for i, v in enumerate(unique_vals)}
        X_cat[:, j] = np.array([mapping[v] for v in vals])
        K           = len(unique_vals)
        K_list.append(K)
        print(f'  {col}: K={K}  values={unique_vals[:8]}'
              f'{"..." if len(unique_vals) > 8 else ""}  -> 0..{K-1}')

    # ---- Save ----
    npz_path = output_dir / 'pm25.npz'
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
    # cbwd is last categorical — use as t-SNE colour label
    all_col_idx   = list(range(len(CONTINUOUS_COLS) + len(CATEGORICAL_COLS)))
    cont_col_idx  = list(range(len(CONTINUOUS_COLS)))
    cat_col_idx   = list(range(len(CONTINUOUS_COLS),
                                len(CONTINUOUS_COLS) + len(CATEGORICAL_COLS)))
    target_col_idx = [len(CONTINUOUS_COLS) + len(CATEGORICAL_COLS) - 1]

    metadata = {
        'dataset':             'Beijing PM2.5',
        'n_samples':           int(n_after),
        'd_cont':              len(CONTINUOUS_COLS),
        'd_cat':               len(CATEGORICAL_COLS),
        'K_list':              K_list,
        'continuous_features': CONTINUOUS_COLS,
        'categorical_features': CATEGORICAL_COLS,
        'target_col':          'cbwd',
        'target_cat_col_idx':  -1,
        'cont_col_idx':        cont_col_idx,
        'cat_col_idx':         cat_col_idx,
        'target_col_idx':      target_col_idx,
        'notes':               (
            '2067 rows with missing pm2.5 dropped. '
            'year/month/day/hour treated as unordered categorical. '
            'cbwd (wind direction) is the target column for t-SNE colouring.'
        ),
    }

    meta_path = output_dir / 'pm25_metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f'Saved: {meta_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess Beijing PM2.5 dataset'
    )
    parser.add_argument('--input',      default='data/raw/PRSA_data_2010_1_1-2014_12_31.csv')
    parser.add_argument('--output-dir', default='data/real')
    args = parser.parse_args()
    preprocess(args.input, args.output_dir)


if __name__ == '__main__':
    main()

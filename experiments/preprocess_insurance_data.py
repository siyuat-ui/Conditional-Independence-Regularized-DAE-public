"""
Preprocess the Medical Cost Personal Dataset (insurance.csv).

Source: https://www.kaggle.com/datasets/mirichoi0218/insurance

Continuous features (d_cont=4):
    age, bmi, children, charges

Categorical features (d_cat=3):
    sex (K=2), smoker (K=2), region (K=4)

No missing values. 1,338 samples.

No t-SNE target — skip_tsne: true in config.

Output:
    data/real/insurance.npz
    data/real/insurance_metadata.json
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path


CONTINUOUS_COLS  = ['age', 'bmi', 'children', 'charges']
CATEGORICAL_COLS = ['sex', 'smoker', 'region']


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
        print(f'  {col}: K={K}  values={unique_vals}  -> 0..{K-1}')

    # ---- Save ----
    npz_path = output_dir / 'insurance.npz'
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

    metadata = {
        'dataset':             'Medical Cost Personal (Insurance)',
        'n_samples':           int(len(df)),
        'd_cont':              len(CONTINUOUS_COLS),
        'd_cat':               len(CATEGORICAL_COLS),
        'K_list':              K_list,
        'continuous_features': CONTINUOUS_COLS,
        'categorical_features': CATEGORICAL_COLS,
        'target_col':          None,
        'target_cat_col_idx':  None,
        'cont_col_idx':        cont_col_idx,
        'cat_col_idx':         cat_col_idx,
        'notes':               (
            'Small dataset (1338 samples). '
            't-SNE skipped (skip_tsne: true in config). '
            'children treated as continuous (0-5 integer count).'
        ),
    }

    meta_path = output_dir / 'insurance_metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f'Saved: {meta_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess Medical Cost Personal (Insurance) dataset'
    )
    parser.add_argument('--input',      default='data/raw/insurance.csv')
    parser.add_argument('--output-dir', default='data/real')
    args = parser.parse_args()
    preprocess(args.input, args.output_dir)


if __name__ == '__main__':
    main()

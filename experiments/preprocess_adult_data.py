"""
Preprocess UCI Adult dataset for DPA vs TabSyn comparison.

Reads adult.data and adult.test from data/real data/adult/,
concatenates, drops rows with missing values (?),
saves raw (unstandardized) continuous features and label-encoded
categorical features to data/real/adult.npz.

Note: continuous features are saved RAW (not standardized) so that
per-rep standardization can be fitted on training splits only.

Usage:
    python experiments/preprocess_adult_data.py
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder


# ============================================================================
# Column definitions
# ============================================================================

COLUMN_NAMES = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country',
    'income'
]

CONTINUOUS_FEATURES = [
    'age', 'fnlwgt', 'education-num',
    'capital-gain', 'capital-loss', 'hours-per-week'
]

CATEGORICAL_FEATURES = [
    'workclass', 'education', 'marital-status', 'occupation',
    'relationship', 'race', 'sex', 'native-country', 'income'
]

# Column indices in the raw CSV (original ordering)
CONT_COL_IDX_RAW = [0, 2, 4, 10, 11, 12]
CAT_COL_IDX_RAW  = [1, 3, 5, 6, 7, 8, 9, 13, 14]
TARGET_COL_IDX   = [14]   # income — treated as categorical, not a special target


# ============================================================================
# Main
# ============================================================================

def preprocess_adult(
    data_dir:   str = 'data/real data/adult',
    output_dir: str = 'data/real',
    seed:       int = 42,
):
    data_dir   = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)

    print('=' * 70)
    print('PREPROCESSING UCI ADULT DATASET')
    print('=' * 70)
    print()

    # ------------------------------------------------------------------
    # 1. Load raw files
    # ------------------------------------------------------------------
    print('Loading adult.data ...')
    df_train = pd.read_csv(
        data_dir / 'adult.data',
        header=None,
        names=COLUMN_NAMES,
        skipinitialspace=True,
    )

    print('Loading adult.test ...')
    df_test = pd.read_csv(
        data_dir / 'adult.test',
        header=None,
        names=COLUMN_NAMES,
        skipinitialspace=True,
        skiprows=1,           # first line is a comment: "|1x3 Cross validator"
    )

    # adult.test income values have a trailing period: "<=50K." -> "<=50K"
    df_test['income'] = df_test['income'].str.rstrip('.')

    # Concatenate
    df = pd.concat([df_train, df_test], ignore_index=True)
    print(f'  Combined rows: {len(df)}')

    # ------------------------------------------------------------------
    # 2. Drop rows with missing values (coded as '?')
    # ------------------------------------------------------------------
    df = df.replace('?', np.nan)
    n_before = len(df)
    df = df.dropna().reset_index(drop=True)
    n_after  = len(df)
    print(f'  After dropping missing values: {n_after} rows '
          f'(dropped {n_before - n_after})')
    print()

    # ------------------------------------------------------------------
    # 3. Strip extra whitespace from all string columns
    # ------------------------------------------------------------------
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].str.strip()

    # ------------------------------------------------------------------
    # 4. Extract continuous features (raw, no standardization)
    # ------------------------------------------------------------------
    print('Continuous features (raw):')
    X_cont = df[CONTINUOUS_FEATURES].values.astype(np.float32)
    for j, feat in enumerate(CONTINUOUS_FEATURES):
        print(f'  {feat}: mean={X_cont[:,j].mean():.2f}  std={X_cont[:,j].std():.2f}'
              f'  range=[{X_cont[:,j].min():.1f}, {X_cont[:,j].max():.1f}]')
    print()

    # ------------------------------------------------------------------
    # 5. Label-encode categorical features
    # ------------------------------------------------------------------
    print('Categorical features:')
    X_cat      = np.zeros((len(df), len(CATEGORICAL_FEATURES)), dtype=np.int32)
    K_list     = []
    encoders   = {}
    cat_mappings = {}

    for j, feat in enumerate(CATEGORICAL_FEATURES):
        le = LabelEncoder()
        X_cat[:, j] = le.fit_transform(df[feat])
        K_j = len(le.classes_)
        K_list.append(K_j)
        encoders[feat] = le
        cat_mappings[feat] = {
            str(i): str(cls) for i, cls in enumerate(le.classes_)
        }
        print(f'  {feat}: K={K_j}  values={list(le.classes_)}')
    print()

    # ------------------------------------------------------------------
    # 6. Save npz
    # ------------------------------------------------------------------
    output_path = output_dir / 'adult.npz'
    np.savez(
        output_path,
        X_cont                = X_cont,
        X_cat                 = X_cat,
        K_list                = np.array(K_list, dtype=np.int32),
        continuous_feature_names  = CONTINUOUS_FEATURES,
        categorical_feature_names = CATEGORICAL_FEATURES,
        cont_col_idx_raw      = np.array(CONT_COL_IDX_RAW, dtype=np.int32),
        cat_col_idx_raw       = np.array(CAT_COL_IDX_RAW,  dtype=np.int32),
        target_col_idx        = np.array(TARGET_COL_IDX,   dtype=np.int32),
        column_names          = COLUMN_NAMES,
    )
    print(f'Saved: {output_path}')

    # ------------------------------------------------------------------
    # 7. Save metadata JSON (needed by run_tabsyn_rep.py to write raw CSVs)
    # ------------------------------------------------------------------
    metadata = {
        'n_samples':                n_after,
        'd_cont':                   len(CONTINUOUS_FEATURES),
        'd_cat':                    len(CATEGORICAL_FEATURES),
        'continuous_features':      CONTINUOUS_FEATURES,
        'categorical_features':     CATEGORICAL_FEATURES,
        'column_names':             COLUMN_NAMES,
        'K_list':                   K_list,
        'cont_col_idx_raw':         CONT_COL_IDX_RAW,
        'cat_col_idx_raw':          CAT_COL_IDX_RAW,
        'target_col_idx':           TARGET_COL_IDX,
        'categorical_mappings':     cat_mappings,
    }
    meta_path = output_dir / 'adult_metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f'Saved: {meta_path}')
    print()

    print('=' * 70)
    print('PREPROCESSING COMPLETE')
    print('=' * 70)
    print(f'  n_samples : {n_after}')
    print(f'  d_cont    : {len(CONTINUOUS_FEATURES)}')
    print(f'  d_cat     : {len(CATEGORICAL_FEATURES)}')
    print(f'  K_list    : {K_list}')
    print()


def main():
    parser = argparse.ArgumentParser(description='Preprocess UCI Adult dataset')
    parser.add_argument('--data-dir',   default='data/real data/adult')
    parser.add_argument('--output-dir', default='data/real')
    parser.add_argument('--seed',       type=int, default=42)
    args = parser.parse_args()
    preprocess_adult(args.data_dir, args.output_dir, args.seed)


if __name__ == '__main__':
    main()

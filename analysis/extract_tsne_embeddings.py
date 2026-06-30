"""
Extract tsne_embeddings.png for rep_000 across all d_latent values and methods
from results/scenarios_structured, and copy them into one flat folder with
descriptive filenames.

Output filenames:
    d_latent_10_ci_reg_0.00_tsne_embeddings.png
    d_latent_10_ci_reg_0.01_tsne_embeddings.png
    ...
    d_latent_20_shen_single_tsne_embeddings.png

Usage:
    python analysis/extract_tsne_embeddings.py \\
        --structured-dir results/scenarios_structured \\
        --output-dir     results/tsne_embeddings_rep000
"""

import argparse
import shutil
from pathlib import Path

D_LATENT_VALUES = [10, 15, 20]

METHODS = [
    'ci_reg_0.00',
    'ci_reg_0.01',
    'ci_reg_0.03',
    'ci_reg_0.10',
    'ci_reg_0.30',
    'ci_reg_0.90',
    'ae',
    'vae',
    'shen_single',
]


def main():
    parser = argparse.ArgumentParser(
        description='Collect rep_000 tsne_embeddings.png into one folder'
    )
    parser.add_argument(
        '--structured-dir', required=True,
        help='Root directory of structured results '
             '(e.g. results/scenarios_structured)'
    )
    parser.add_argument(
        '--output-dir', default='results/tsne_embeddings_rep000',
        help='Output folder for collected PNGs'
    )
    args = parser.parse_args()

    structured_dir = Path(args.structured_dir)
    output_dir     = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied  = 0
    missing = []

    for d_latent in D_LATENT_VALUES:
        for method in METHODS:
            # Search across all batch_* subdirectories
            candidates = sorted(
                structured_dir.glob(
                    f'batch_*/d_latent_{d_latent}/rep_000/{method}/tsne_embeddings.png'
                )
            )

            if not candidates:
                missing.append(f'd_latent_{d_latent} / {method}')
                continue

            # Take the first match (all batches have identical fixed params
            # so any rep_000 is equivalent)
            src = candidates[0]
            dst = output_dir / f'd_latent_{d_latent}_{method}_tsne_embeddings.png'
            shutil.copy2(src, dst)
            print(f'  Copied: {dst.name}')
            copied += 1

    print(f'\nDone. {copied} files copied to {output_dir}')
    if missing:
        print(f'\nMissing ({len(missing)}):')
        for m in missing:
            print(f'  {m}')


if __name__ == '__main__':
    main()

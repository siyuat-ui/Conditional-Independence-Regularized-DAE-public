# Conditional-Independence-Regularized Distributional Autoencoders for Mixed-Type Data

This repository contains the official implementation of the paper:

> **Conditional-Independence-Regularized Distributional Autoencoders for Mixed-Type Data**  
> Siyuan Tang, Gongjun Xu, Ji Zhu  
> Department of Statistics, University of Michigan  
> Accepted by *STAI-X 2026*

---

## Overview

We introduce **CI-Reg**, a framework for learning low-dimensional representations of mixed-type tabular data (numerical + categorical) through conditional distribution matching and structural regularization. The method combines:

- An **energy-score-based objective** for numerical variables
- A **likelihood-based objective** for categorical variables
- An **auxiliary conditional independence regularization** term that encourages the learned representation to capture the dependence between numerical and categorical components

The key theoretical result (Theorem 1) shows that the optimal encoder balances unexplained numerical variability, conditional entropy of categorical variables, and residual conditional mutual information between the two variable types.

---

## Requirements

```
python >= 3.10
torch >= 2.2.0
scikit-learn >= 1.5.0
numpy
scipy
pandas
matplotlib
seaborn
pyyaml
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Methods

| Method | Description |
|--------|-------------|
| **CI-Reg** | Proposed method: split decoder DPA with CI regularization |
| **CI-Reg-0** | Ablation: same architecture, no CI regularization (λ_CInd = 0) |
| **DPA** | Single-decoder DPA (Shen & Meinshausen, 2024) |
| **AE** | Vanilla autoencoder |
| **VAE** | Vanilla variational autoencoder |
| **DDPM** | Denoising diffusion probabilistic model (Ho et al., 2020) |

---

## Quick Start

### 1. Simulation Study

```bash
# Quick local test (tiny model, 2 reps, 3 epochs — completes in < 1 minute)
python experiments/run_scenarios_warmstart.py \
    --scenario-id 0 \
    --config experiments/configs/scenario_grid_warmstart_test.yaml \
    --output-dir results/scenarios_test/local

# Full simulation, single scenario (scenario 0 = K=8, d_z=10)
python experiments/run_scenarios_warmstart.py \
    --scenario-id 0 \
    --config experiments/configs/scenario_grid.yaml \
    --output-dir results/scenarios/local
```

### 2. Real Data Experiments

Preprocess datasets first (requires raw files downloaded from UCI / Kaggle; see [Datasets](#datasets)):

```bash
python experiments/preprocess_adult_data.py
python experiments/preprocess_insurance_data.py
python experiments/preprocess_shoppers_data.py
python experiments/preprocess_pm25_data.py
```

Run a single rep:

```bash
python experiments/run_adult_comparison.py \
    --config experiments/configs/adult_dpa.yaml \
    --rep 0
```

### 3. Sensitivity Analysis

```bash
# task-id encodes scenario_idx * n_reps + rep_idx
python experiments/run_sensitivity_scenarios.py \
    --config experiments/configs/sensitivity_scenarios.yaml \
    --task-id 0
```

---

## Reproducing Paper Results

All experiments below run sequentially on a single machine. A GPU is strongly recommended — runtimes on CPU will be substantially longer. The test configs (e.g. `scenario_grid_warmstart_test.yaml`) use tiny models and few epochs for quick verification on any hardware.

### Simulation (Section 4.1 and Appendix C.1)

**Step 1 — Run representation-learning methods** (CI-Reg, CI-Reg-0, AE, VAE, DPA):

```bash
for i in $(seq 0 11); do
    python experiments/run_scenarios_warmstart.py \
        --scenario-id $i \
        --config experiments/configs/scenario_grid.yaml \
        --output-dir results/scenarios/local
done
```

**Step 2 — Run DDPM baseline:**

```bash
for i in $(seq 0 11); do
    python experiments/run_diffusion_scenarios.py \
        --scenario-id $i \
        --config experiments/configs/scenario_ddpm_simulation.yaml \
        --output-dir results/scenarios_ddpm/local
done
```

**Step 3 — Plot (reads both result directories):**

```bash
python analysis/plot_scenarios_with_ddpm.py \
    --warmstart-summary results/scenarios/local/overall_summary.json \
    --ddpm-dir results/scenarios_ddpm/local \
    --output-dir results/scenarios/local/plots
```

### Sensitivity Analysis (Appendix C.2)

```bash
for i in $(seq 0 119); do
    python experiments/run_sensitivity_scenarios.py \
        --config experiments/configs/sensitivity_scenarios.yaml \
        --task-id $i
done

python analysis/plot_sensitivity_scenarios.py \
    --results-dir results/sensitivity_scenarios \
    --config experiments/configs/sensitivity_scenarios.yaml
```

### Real Data (Section 4.2 and Appendix C.4)

**Step 1 — Run representation-learning methods:**

```bash
# Adult, Shoppers, PM2.5: reps 0–9
for dataset in adult shoppers pm25; do
    for i in $(seq 0 9); do
        python experiments/run_adult_comparison.py \
            --config experiments/configs/${dataset}_dpa.yaml \
            --rep $i
    done
done

# Insurance: reps 20–29 (used in the manuscript)
for i in $(seq 20 29); do
    python experiments/run_adult_comparison.py \
        --config experiments/configs/insurance_dpa.yaml \
        --rep $i
done
```

**Step 2 — Run DDPM baseline:**

```bash
for dataset in adult insurance shoppers pm25; do
    for i in $(seq 0 9); do
        python experiments/run_diffusion_real.py \
            --config experiments/configs/${dataset}_ddpm.yaml \
            --rep $i
    done
done
```

**Step 3 — Aggregate and plot:**

```bash
for dataset in adult shoppers pm25; do
    python experiments/aggregate_results.py \
        --results-dir results/${dataset}_comparison \
        --config experiments/configs/${dataset}_dpa.yaml
done
# Insurance uses reps 20–29
python experiments/aggregate_results.py \
    --results-dir results/insurance_comparison \
    --config experiments/configs/insurance_dpa.yaml \
    --reps 20-29

python analysis/plot_real_data_with_ddpm.py \
    --comparison-dirs results/adult_comparison \
                      results/insurance_comparison \
                      results/shoppers_comparison \
                      results/pm25_comparison \
    --ddpm-dirs       results/adult_ddpm \
                      results/insurance_ddpm \
                      results/shoppers_ddpm \
                      results/pm25_ddpm \
    --output-dir      results/real_comparison_with_ddpm/plots
```

Approximate runtime: 2–4 h per dataset on GPU.

---

## Datasets

Download links:
- **Adult**: https://archive.ics.uci.edu/dataset/2/adult
- **Insurance**: https://www.kaggle.com/datasets/mirichoi0218/insurance
- **Shoppers**: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **PM2.5**: https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data

---

## Citation

If you find this code useful, please cite:

```bibtex
@inproceedings{tang2026ciregdpa,
  title     = {Conditional-Independence-Regularized Distributional Autoencoders for Mixed-Type Data},
  author    = {Tang, Siyuan and Xu, Gongjun and Zhu, Ji},
  booktitle = {STAI-X 2026},
  year      = {2026}
}
```

---

## Acknowledgements

This work builds on the Distributional Principal Autoencoder framework of [Shen and Meinshausen (2024)](https://arxiv.org/abs/2404.13649). The DDPM baseline follows [Ho et al. (2020)](https://arxiv.org/abs/2006.11239).

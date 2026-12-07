# Graph Neural Networks for Explainable Soil–Crop–Climate Interaction Modeling and Precision Agriculture Decision Support

A reproducible, leakage-free machine learning and Graph Neural Network (GNN) evaluation framework for crop classification, attribution fidelity, post-hoc calibration, and selective prediction under environmental distribution shifts.

---

## Overview

Agricultural tabular models treat each soil–climate observation as an independent row, overlooking relational structure across similar environments. This repository implements an auditable, inductive evaluation pipeline comparing **14 models and controls** (including GCN, Graph Attention Networks, Hybrid GAT+Local embeddings, HistGradientBoosting, Random Forest, MLP, kNN, and Label Spreading) across three evaluation protocols, four outer partitions, and three training seeds (`504` selected fits).

Rather than assuming graph superiority, the study enforces pre-specified statistical decision rules (`PROTOCOL.md`, `REVISION_PROTOCOL.md`, `config.json`) to independently test:
1. **Environmental Generalization (RQ1):** Degradation from matched-size stratified random splits to held-out exact climate-signature groups and climate-cluster groups.
2. **Graph & Explanation Signal (RQ2):** Degree-preserving random-edge and self-edge-only ablations, paired with feature and edge deletion/insertion perturbation curves.
3. **Calibration & Selective Prediction (RQ3):** Out-of-fold probability calibration via validation-fitted temperature scaling (NLL, Brier, ECE) and risk–coverage abstention curves (AURC).

---

## Dataset & Provenance

* **Dataset Link (Mendeley Data):** [Crop Recommendation using Soil Properties and Weather Prediction Dataset (Version 1)](https://data.mendeley.com/datasets/8v757rr4st)
* **Persistent DOI:** [`https://doi.org/10.17632/8v757rr4st.1`](https://doi.org/10.17632/8v757rr4st.1)
* **License:** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC BY-NC-ND 4.0`)
* **Dimensions:** `3,867` rows, `28` input features, `12` crop/land-use classes (`Barley`, `Bean`, `Dagussa`, `Fallow`, `Maize`, `Niger seed`, `Pea`, `Potato`, `Red Pepper`, `Sorghum`, `Teff`, `Wheat`).
* **Integrity Checksum (SHA-256):** `blab02458ab1d3862189d58721c537fa66f15b8ac7ddf590a3c9a92a32695878`
* **Feature Groups:**
  * **Soil (7):** `Soilcolor` (normalized to 9 lexical categories), `Ph`, `K`, `P`, `N`, `Zn`, `S`
  * **Seasonal Climate (16):** `QV2M`, `T2M_MAX`, `T2M_MIN`, `PRECTOTCORR` across Winter (`W`), Spring (`Sp`), Summer (`Su`), and Autumn (`Au`)
  * **Other Climate (5):** `WD10M`, `GWETTOP`, `CLOUD_AMT`, `WS2M_RANGE`, `PS`
* **Environmental Grouping:** 16 exact climate-signature groups (sizes 8–693) and 8 frozen climate-cluster groups.

> **Data Setup:** Per the dataset provenance protocol and `CC BY-NC-ND 4.0` license, the raw CSV (`data/crops.csv`) is excluded from this repository via `.gitignore`. Download the dataset directly from [Mendeley Data](https://data.mendeley.com/datasets/8v757rr4st) and place it at `data/crops.csv` before running the scripts.

---

## Repository Structure

```text
├── config.json                  # Frozen hyperparameters, seeds, and tuning budgets
├── PROTOCOL.md                  # Pre-specified hypotheses, splits, and bootstrap criteria
├── REVISION_PROTOCOL.md         # Extended protocol and revision audit rules
├── CODE_EXPLANATION.md          # Detailed walkthrough of modules and execution flow
├── SETUP_AND_RUN.txt            # Step-by-step setup and command reference
├── requirements.txt             # Python dependencies (CPU PyTorch, NumPy, SciPy, scikit-learn, NetworkX)
├── ML_Project_Paper_Final.pdf   # Full literature survey (43 papers) and experimental report
├── soilcrop/                    # Core package: preprocessing, kNN graph builders, PyTorch GCN/GAT, XAI, calibration
├── tests/                       # Unit and invariant checks (leakage, degree preservation, inductive query isolation)
├── examples/                    # Sample query inputs for inference testing
├── literature/                  # Survey metadata and Crossref verification ledger
├── data/
│   └── crops.csv                # Input dataset (excluded from Git; download from Mendeley Data and place locally)
├── results/                     # Primary experiment outputs, checkpoints, and metrics
├── results_v2/                  # Revision experiment outputs and extended diagnostics
├── run.py                       # Main training and evaluation pipeline
├── run_revision.py              # Revision pipeline execution
├── predict.py                   # Single-query inductive CLI inference
├── predict_revision.py          # Revision single-query inductive CLI inference
├── analyze.py                   # Out-of-fold pooling, paired group bootstrap, and statistical tables
├── analyze_revision.py          # Revision statistical analysis
├── refresh_explanations.py      # Re-run feature and edge perturbation attributions on saved checkpoints
├── diagnose.py                  # Error, group-support, and calibration diagnostics
├── verify_results.py            # Automated reproducibility and invariant verification
├── verify_revision.py           # Verification checks for revision outputs
└── visualize_project.py         # Generates figures (group heatmaps, F1 bars, deletion/insertion, risk-coverage, confusion matrix)

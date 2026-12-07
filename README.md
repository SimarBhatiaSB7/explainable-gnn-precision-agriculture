# Graph Neural Networks for Explainable Soil–Crop–Climate Interaction Modeling and Precision Agriculture Decision Support

**A reproducible, leakage-free evaluation of Graph Neural Networks and conventional machine learning models for crop classification under environmental distribution shifts.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-orange?logo=pytorch)
![ML](https://img.shields.io/badge/Domain-Machine%20Learning-green)
![Research](https://img.shields.io/badge/Project-Research-purple)

---

## Overview

This project investigates whether Graph Neural Networks can improve crop recommendation by modeling relationships between soil and climate conditions.

It implements a reproducible evaluation framework comparing **14 machine learning models and controls**, including GCN, GAT, Hybrid GAT, Random Forest, HistGradientBoosting, MLP, kNN and Label Spreading.

The framework evaluates models across three protocols, four outer partitions and three training seeds (**504 selected fits**).

### Research Questions

| ID | Objective |
|---|---|
| RQ1 | Evaluate generalization across unseen environmental conditions. |
| RQ2 | Measure graph contribution and explanation fidelity. |
| RQ3 | Evaluate calibration and selective prediction under distribution shifts. |

## Dataset

**Crop Recommendation using Soil Properties and Weather Prediction Dataset**

- Source: [Mendeley Data](https://data.mendeley.com/datasets/8v757rr4st)
- DOI: [10.17632/8v757rr4st.1](https://doi.org/10.17632/8v757rr4st.1)
- License: CC BY-NC-ND 4.0
- Observations: 3,867
- Features: 28
- Classes: 12

**Feature composition**

| Category | Features |
|---|---:|
| Soil properties | 7 |
| Seasonal climate | 16 |
| Other climate | 5 |
| **Total** | **28** |

The dataset contains 16 exact climate-signature groups and 8 climate-cluster groups.

---

## Methodology

### RQ1 – Environmental Generalization

Three evaluation protocols:

- Random stratified splits.
- Exact climate-signature group holdout.
- Climate-cluster group holdout.

### RQ2 – Graph and Explainability

- Semantic graph construction.
- Degree-preserving random-edge ablation.
- Self-edge-only controls.
- Feature and edge deletion/insertion.
- Leave-one-feature-out attribution.

### RQ3 – Calibration and Selective Prediction

- Temperature scaling.
- Negative Log-Likelihood (NLL).
- Brier Score.
- Expected Calibration Error (ECE).
- Entropy-based abstention.
- Risk–coverage curves and AURC.

All calibration is fitted using validation predictions.

---

## Experimental Results

### Model Comparison

| Model | Random F1 | Exact-Group F1 | Cluster-Group F1 |
|---|---:|---:|---:|
| HistGradientBoosting | 0.220 | **0.113** | 0.113 |
| Random Forest | **0.250** | 0.104 | **0.121** |
| kNN | 0.213 | 0.100 | 0.104 |
| GAT (Soil Graph) | 0.187 | 0.096 | 0.109 |
| GCN (Combined) | 0.227 | 0.090 | 0.103 |
| GAT (Combined) | 0.225 | 0.088 | 0.090 |
| Hybrid GAT + Local | 0.238 | 0.082 | 0.084 |
| MLP | 0.229 | 0.080 | 0.089 |

### Key Findings

**1. Environmental Generalization**

- HistGradientBoosting achieves the highest exact-group Macro-F1 (0.113).
- Random Forest achieves the highest cluster-group Macro-F1 (0.121).
- GAT Combined − HistGradientBoosting: -0.021 pooled OOF Macro-F1.
- 95% group-bootstrap CI: [-0.057, +0.010].

**2. Graph Contribution**

- Semantic edges outperform degree-preserving random edges by +0.035 exact OOF Macro-F1.
- `marginal_loo` achieves stronger comprehensiveness than random attribution (0.1219 vs. 0.0475).

**3. Selective Prediction**

Entropy-based abstention reduces classification error from 72.3% to 44.8% at 67% prediction coverage.

### Conclusion

Graph structures provide measurable predictive signals, but do not necessarily improve environmental generalization. Conventional tree-based models outperform the evaluated graph models under held-out environmental conditions.

---

## Repository Structure

```text
├── config.json
├── PROTOCOL.md
├── REVISION_PROTOCOL.md
├── CODE_EXPLANATION.md
├── SETUP_AND_RUN.txt
├── requirements.txt
│
├── soilcrop/
├── tests/
├── examples/
├── literature/
├── data/
│   └── crops.csv
│
├── results/
├── results_v2/
│
├── run.py
├── run_revision.py
├── predict.py
├── predict_revision.py
├── analyze.py
├── analyze_revision.py
├── refresh_explanations.py
├── diagnose.py
├── verify_results.py
├── verify_revision.py
└── visualize_project.py
```
## Reproducibility

The framework incorporates:

- Fixed random seeds and frozen configurations.
- Group-held-out evaluation.
- Leakage prevention and inductive query isolation.
- Validation-only probability calibration.
- Out-of-fold predictions.
- Paired group-bootstrap confidence intervals.
- Automated graph and evaluation invariant checks.

See `PROTOCOL.md` and `REVISION_PROTOCOL.md` for details.

---

## References

**Base Paper**

Reddy, L. N., & Kadiri, P. (2026). *Enhancing crop recommendation through graph attention and tabular deep learning on soil-climate datasets.* Discover Computing, 29, 570.

[DOI: 10.1007/s10791-026-10487-1](https://doi.org/10.1007/s10791-026-10487-1)

**Dataset**

Alemu, Sltanu. (2024). *Crop Recommendation using Soil Properties and Weather Prediction Dataset* (Version 1). Mendeley Data.

[DOI: 10.17632/8v757rr4st.1](https://doi.org/10.17632/8v757rr4st.1)

---

**Technologies:** Python · PyTorch · scikit-learn · NetworkX · NumPy · SciPy

**Research Areas:** Graph Neural Networks · Explainable AI · Precision Agriculture · Environmental Distribution Shift · Model Calibration

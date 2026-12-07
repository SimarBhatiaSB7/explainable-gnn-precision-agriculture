# Soil crop climate classification under environmental group shift

**Updated model entry point:** use `predict_revision.py` and see [README_REVISION.md](README_REVISION.md) for the revised GATv2 models, calibration and explicit abstention. The original V1 experiments and commands below remain available for comparison.

Research implementation accompanying the extended report. Predicts **recorded crop labels**, not optimal planting choices. The source proposal is extended with a controlled protocol, completed model experiments, graph controls, explanation tests, calibration and selective prediction.

## Quick start on this laptop

Open PowerShell in `X:\projects\soil_crop_research`.

```powershell
.\.venv\Scripts\python.exe run.py --audit-only
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe refresh_explanations.py
.\.venv\Scripts\python.exe analyze.py
.\.venv\Scripts\python.exe -m pytest -q
```

Completed fits are resumed automatically from `complete.json`. Changing config or data requires a new output directory. Outputs are written per fit; stop between fits for clean interruption. A fit without a completion marker is recomputed on restart. An epoch-by-epoch interruption does not resume its optimizer state. The small CPU models are saved at their best validation epoch.

The local raw data copy is `data/crops.csv`. It is unchanged and excluded from the distributable ZIP. Source metadata: <https://doi.org/10.17632/8v757rr4st.1>. The provided file must be independently matched to repository assets before public release; coordinates, units, years and label meaning are not recoverable from the local schema alone. No paid AI API is used by this project.

## Install on another computer

Use Python 3.12, create a virtual environment, then install `requirements.txt` (or `requirements-lock.txt` for the measured environment). Put the user-supplied CSV at `data/crops.csv`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe refresh_explanations.py
.\.venv\Scripts\python.exe analyze.py
```

CPU PyTorch is sufficient. A GPU is not required. The environment on the original laptop inherits the bundled Codex runtime for document libraries; a portable installation should install all listed requirements.

## Predict and explain new rows

Inputs must have the original feature names. A `label` column is ignored during inference. Only load trusted joblib/pickle model files; loading them executes Python serialization.

```powershell
.\.venv\Scripts\python.exe predict.py --model results/runs/exact_0/GAT_combined_42/model.joblib --input data/crops.csv --output output/predictions.csv
```

For a small sample, use `examples/prediction_input.csv` (three rows copied locally for a smoke test; excluded from the public archive with the raw data). The predictor includes marginal feature effects for graph models. The acceptance flag uses the stored validation maximum-probability threshold, not a deployment safety guarantee. Every saved bundle is a fold model trained on its recorded training rows; no final all-data advisory model is claimed. A full-data fit would need a separate calibration design and external validation.

## Research design

- Primary comparison: combined GAT versus histogram gradient boosting, exact environmental groups, fixed 12-class macro-F1.
- 16 exact climate signatures, plus 8 clusters of unique climate signatures as a grouping sensitivity check. These are not verified sites.
- Four outer folds per grouped protocol; fixed held-out validation groups within outer development data. Corresponding random splits match all partition sizes exactly.
- Three training seeds, two candidate configurations per nontrivial model, one fixed majority baseline.
- Fourteen models: majority prior, logistic regression, Random Forest, histogram gradient boosting, kNN, inductive label spreading, MLP, GCN combined, GAT soil/climate/combined/random/self, and graph-local concatenation hybrid.
- Training graphs never include validation/test nodes. New queries read training references and do not communicate with other queries.
- Random training edges preserve each node degree. Self-only GAT is the no-message control.
- Temperature and approximately 80 percent coverage thresholds use validation groups. Confidence comparisons include probability, entropy, training-neighbour distance and across-seed disagreement.
- Paired whole-group bootstrap: 2000 resamples; point gain >=0.01 plus interval above zero for the primary practical-improvement criterion. Secondary comparisons are exploratory.

Read `PROTOCOL.md` for the hypotheses, nulls, assumptions and exact rules. Do not select a best model or confidence signal using final test performance and then call it independently validated.

## Files

| File or directory | Purpose |
| --- | --- |
| `soilcrop/data.py` | Audit, colour rules, grouping, splits and fitted preprocessing |
| `soilcrop/models.py` | Baselines and direct PyTorch GCN/GAT with independent queries |
| `soilcrop/metrics.py` | Probability metrics, temperature, risk and bootstrap |
| `soilcrop/explain.py` | Feature and edge deletion/insertion tests |
| `run.py` | Resumable fits and raw prediction capture |
| `refresh_explanations.py` | Independent-donor explanation evaluation from checkpoints |
| `analyze.py` | Tables, intervals, conditions and figures |
| `predict.py` | Class probabilities, confidence and marginal explanations |
| `tests/` | Meaningful isolation, graph and calibration checks |
| `literature/` | Core content review and original-bibliography metadata audit |
| `results/` | Raw measured results, row splits, checkpoints and figures |
| `output/` | Extended report and prediction example |
| `build_report.py` | Regenerates the DOCX using measured results |

## Interpretation limits

Fallow remains undefined. The raw file includes one anomalous colour value containing editing text; its original string is audited. Fixed lexical rules produce 9 colour categories, not the 8 asserted in the proposal. No synthetic location or date is added. Recorded classes do not establish crop suitability or yield benefit.

Climate grouping uses the whole unlabeled set only to freeze evaluation groups. All classifier preprocessing is training-only. Confidence scaling on validation groups does not guarantee calibration after shift. Seeds do not increase the number of independent environments. Bootstrap intervals condition on fitted models and have few groups. Random-to-group degradation compares different cohorts and is descriptive.

The graph models have one message-passing layer; the hybrid is not an exact reimplementation of GeoTab-CRS. No first-of-its-kind architecture, causal interaction discovery, exhaustive SOTA superiority, plagiarism score or journal acceptance is claimed. Transformer, seasonal/annual ablation, noise-injection and Streamlit experiments were agreed optional and are not part of the required implementation.

Training time includes both candidates. Memory is process-wide high-water working set, not isolated model peak. LabelPropagation names the sklearn LabelSpreading estimator with training labels only and an inductive query step. Full benchmark artifacts enable detailed follow-up.

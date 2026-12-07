# Revised crop classification study

The original implementation and `results/` are preserved. `results_v2/` contains the exploratory revision of 28 October 2026. Read `REVISION_PROTOCOL.md` before interpreting comparisons. The revised study reuses already examined test groups and is not an independent confirmatory validation.

## Run the revised predictor on this laptop

```powershell
cd X:\projects\soil_crop_research
.\.venv\Scripts\python.exe predict_revision.py --input examples/prediction_input.csv --explain --output output/v2/predictions.csv
```

The default bundle is selected by **validation macro-F1**, among model families in exact fold 0 seed 42. It is a fold model, not a model fitted to all data. To inspect revised GAT predictions explicitly:

```powershell
.\.venv\Scripts\python.exe predict_revision.py --model results_v2/runs/exact_0/ResidualGATv2_42/model.joblib --input examples/prediction_input.csv --explain --output output/v2/gat_predictions.csv
```

Input is the same original 28-feature CSV; `label` is not required for prediction and is ignored if present. Units and seasonal conventions must match the dataset. Outputs include prediction, top-three probabilities, entropy, reference distance, calibration method, acceptance flag, and an explicit abstention status. `--explain` adds fixed-graph marginal feature effects for neural models. Tree models do not supply neural attributions through this flag.

`accepted = False` is expected when validation evidence cannot support the selected error criterion. It is not a program failure. A successful acceptance is a validation heuristic, never a guarantee after shift. High confidence is not forced. Fallow remains an undefined label, not an instruction to leave land fallow.

## Reproduce the revision

```powershell
.\.venv\Scripts\python.exe diagnose.py
.\.venv\Scripts\python.exe run_revision.py
.\.venv\Scripts\python.exe analyze_revision.py
.\.venv\Scripts\python.exe -m pytest -q
```

Completed selected fits resume from markers. Four candidates are tuned once on seed 42 for each family/split; the selected candidate is repeated on seeds 43 and 44. Thus the completed design has 216 selected models and 432 candidate/repeat fits. Interrupted uncompleted fits restart. Source/protocol/data fingerprints protect resume against substantive revision changes.

The initial workers used eight PyTorch threads; workers were resumed with two threads to avoid oversubscription. Records added after the cap include `torch_threads`. Cross-model runtime comparisons are descriptive. Float32 probability sums can trigger sklearn tolerance warnings during prior blending; the analysis renormalizes probabilities in float64 before final metric reporting.

## What changed

- Consistent fixed-k references in training and prediction, with self-neighbours excluded.
- Train-only log transforms for non-pH soil measurements and robust scaling.
- Balanced soil/climate distance contributions; soil-only and mixed candidates.
- Dynamic GATv2 attention, a local residual branch and a learned gate.
- Matched local, pure-graph and random-reference controls.
- Expanded but fixed validation-only search and stronger tabular comparators.
- Calibration selection across held-out validation groups, including identity as a valid choice.
- Conservative validation-evidence abstention and reference-distance screening.

These are combinations of established methods. The evidence supports only measured improvements under the stated limited design; external validation, data provenance/units, target venue and plagiarism checking remain necessary for submission.

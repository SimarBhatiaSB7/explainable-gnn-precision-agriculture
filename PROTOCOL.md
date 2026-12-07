# Frozen analysis protocol

Protocol date: 22 October 2026. Written after the label/group audit and before model results.

## Task and scope
Predict the recorded crop label, including the unresolved label Fallow. Do not infer optimal suitability, yield, causal effects or site identity. The exact climate signatures and 8-cluster partition define environmental proxies. Full unlabeled unique climate signatures are standardized and clustered only to design the cluster sensitivity experiment; training features are always fitted independently on training rows.

## Audit decision
Proceed with limitations if there are at least 8 exact groups and every label occurs in at least 2 groups. Otherwise halt model execution. This audit threshold permits an exploratory study; it does not guarantee strong inference. Report every partition's class coverage and unsupported test labels. Do not choose partitions based on model scores. No removal of Fallow or rare classes after inspecting results.

## Questions and hypotheses
RQ1: Do similarity graphs degrade less than tabular models under held-out environmental groups, and under which pre-specified conditions (mean reference-neighbour distance, class training support, group size)? H1: the primary GAT improves absolute grouped macro-F1 and reduces the random-to-group performance loss relative to HistGB. H01: there is no gain. The primary inferential endpoint is the absolute grouped difference; degradation is descriptive because random and grouped test cohorts differ.

RQ2: Do graph edges and explanation rankings carry signal? H2a: the combined GAT outperforms the random-edge and no-graph controls. H2b: feature and edge attribution rankings beat random rankings in marginal-replacement deletion/insertion tests. Nulls: neither meaningful edges nor ranked explanations provide gain.

RQ3: Does validation-group temperature scaling transfer to unseen test groups, and does abstention reduce errors? H3a: scaling reduces test NLL/Brier. H3b: uncertainty ranking reduces risk below full-coverage risk. Nulls: no transfer and no risk reduction. Calibration and discrimination are distinct outcomes.

## Design and budgets
4 outer GroupKFold folds for exact signatures, 4 for climate clusters; 25 percent of outer-development groups are held out by a fixed GroupShuffleSplit for validation. A random split accompanies each exact fold with exactly matched training/validation/test counts. Rare labels may be absent; record this without reseeding until favourable. Schema of 12 classes is fixed and macro-F1 includes all 12; also report present-class macro-F1 and balanced accuracy over present test classes.

Seeds 42, 43, 44 repeat model training on fixed folds. Each nontrivial model has exactly 2 candidate configurations, chosen by validation macro-F1. Majority has 1 fixed configuration. All neural architectures have 100 maximum epochs, validation every 2 epochs and patience 15. Seeds do not create additional independent environments. Training is CPU-only with 2 threads where supported.

Primary comparison: GAT_combined minus HistGB, exact-group pooled out-of-fold predictions, seed-averaged metric differences. Resample the 16 whole groups with replacement 2000 times; identical sampled rows for both models. Claim statistical improvement only if the 95 percent interval lies above zero, and practical improvement only if the point difference is at least 0.01 macro-F1. Report the small-group uncertainty and that the interval conditions on the fitted models, not new retraining. Other comparisons are exploratory, with no unadjusted confirmatory claims.

## Graph and deployment rules
One graph layer followed by a classifier. Symmetric training kNN graphs plus self loops. Soil, climate, combined variants; k in {5,10}. A GCN baseline uses symmetric normalization. The GAT uses 4 heads and 32 total hidden channels. Hybrid concatenates graph and local embeddings. Random training graphs use double-edge swaps, preserving every node degree; query references are uniformly sampled with the same k. The random control isolates an architecture with nonsemantic edges, not a second independent hyperparameter search for graphs. Query observations read training references only; they never update reference representations or communicate with other queries.

LabelPropagation is implemented by sklearn LabelSpreading, trained solely on labelled training rows, followed by its inductive out-of-sample prediction. It is a label-spreading baseline, not a transductive test-graph method. kNN is supervised reference voting. Their distinction is limited when all reference labels are known.

## Explanations and confidence
Evaluate gradient-times-input, leave-one-feature-block-out marginal effects, and random rankings on GAT_combined seed 42 in each grouped fold. Marginal replacement samples a complete training row as a common donor, replacing selected numeric columns and soil-colour dummies as one categorical block. This preserves covariance among jointly replaced columns but not between replaced and retained columns. Fixed graph connectivity during feature tests isolates model feature sensitivity; edge tests use masks with self edges retained. Evaluate 6 test rows per grouped fold, stratified by group where possible, 12 donors, fractions 0, .25, .5, .75, 1. Edge attribution compares gradient masks, leave-one-edge-out scores, and random order. Report signed comprehensiveness and sufficiency gaps; explanations need not be positive. No causal/agronomic validity claim. Implementation clarification before final explanation analysis: ranking and evaluation use independently drawn donor sets; no predictive endpoint or model-selection rule changes.

Fit scalar temperature on validation groups only; also apply analogous row-validation calibration to the secondary random design. Confidence signals: max probability, negative entropy, negative reference distance, and across-seed disagreement. Report risk-coverage and per-class coverage at a threshold fitted for approximately 80 percent validation coverage. Ensemble temperature is fitted separately on averaged validation probabilities. Test risk-coverage is retrospective evaluation, never threshold tuning.

## Optional scope
Seasonal/annual ablations, noise injection, tabular transformers, and a web demo are optional, not required for completion. Reference review is targeted rather than a claimed systematic 50-to-150-paper survey. Any publication, plagiarism or agronomic validation still requires the corresponding external checks.

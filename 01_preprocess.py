from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
K_NEIGHBORS = 5
MIN_COLOR_COUNT = 20      
SPLIT_MODE = "group"   
SPLIT_FRACS = (0.70, 0.15, 0.15)

# Step 3 - Inspect every file
print("=" * 70)
print("STEP 3: FILE INSPECTION")
print("=" * 70)

for path in sorted(RAW_DIR.rglob("*")):
    if path.suffix.lower() == ".csv":
        df_ = pd.read_csv(path)
        print(f"\nFILE: {path}")
        print(f"SHAPE: {df_.shape}")
        print(f"COLUMNS: {df_.columns.tolist()}")
        print(df_.head(3).to_string(index=False))
        print("\nMISSING VALUES:")
        print(df_.isna().sum().sort_values(ascending=False).head(15))

# Step 4 - Load the dataset
CONFIG = {
    "data_file": "Crop Recommendation using Soil Properties and Weather Prediction.csv",
    "crop_label": "label",
    "soil_features": ["Ph", "K", "P", "N", "Zn", "S"],
    "soil_categorical": ["Soilcolor"],
    "climate_features": [
        "QV2M-W", "QV2M-Sp", "QV2M-Su", "QV2M-Au",
        "T2M_MAX-W", "T2M_MAX-Sp", "T2M_MAX-Su", "T2M_MAX-Au",
        "T2M_MIN-W", "T2M_MIN-Sp", "T2M_MIN-Su", "T2M_MIN-Au",
        "PRECTOTCORR-W", "PRECTOTCORR-Sp", "PRECTOTCORR-Su", "PRECTOTCORR-Au",
        "WD10M", "GWETTOP", "CLOUD_AMT", "WS2M_RANGE", "PS",
    ],
}


def find_data_file(raw_dir: Path, name: str) -> Path:
    """Exact name first; otherwise accept a single CSV that looks like the dataset
    (handles spaces vs underscores in the downloaded filename)."""
    exact = raw_dir / name
    if exact.exists():
        return exact
    cands = [
        p for p in raw_dir.rglob("*.csv")
        if "crop" in p.name.lower() and "recommendation" in p.name.lower()
    ]
    if len(cands) == 1:
        return cands[0]
    raise FileNotFoundError(f"Cannot find {exact} (candidates: {cands}).")


path = find_data_file(RAW_DIR, CONFIG["data_file"])
df = pd.read_csv(path)

print("\n" + "=" * 70)
print("STEP 4: LOADED DATASET")
print("=" * 70)
print(f"File:    {path}")
print(f"Shape:   {df.shape}")
print(f"Columns: {df.columns.tolist()}")


# Step 5 - Clean and validate
print("\n" + "=" * 70)
print("STEP 5: CLEANING & VALIDATION")
print("=" * 70)

numeric_cols = CONFIG["soil_features"] + CONFIG["climate_features"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

n_dups = int(df.duplicated().sum())
print(f"Duplicate rows (fully identical, NOT dropped): {n_dups}")

missing = df[numeric_cols + [CONFIG["crop_label"], "Soilcolor"]].isna().sum()
print("\nMissing values per column:")
print(missing[missing > 0] if missing.sum() > 0 else "  None")

n_before = len(df)
df[CONFIG["crop_label"]] = df[CONFIG["crop_label"]].astype("string").str.strip()
df = df.dropna(subset=[CONFIG["crop_label"]]).reset_index(drop=True)
print(f"\nRows dropped for missing crop label: {n_before - len(df)}  -> shape {df.shape}")

# Outlier / plausibility report
print("\nOUTLIER REPORT (extreme = outside 3 x IQR; plausibility = physical range)")
nonneg_cols = [c for c in numeric_cols if not c.startswith("T2M")]
outlier_rows = []
for col in numeric_cols:
    s = df[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    n_extreme = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
    n_bad = 0
    if col == "Ph":
        n_bad = int(((s < 0) | (s > 14)).sum())
    elif col == "GWETTOP":
        n_bad = int(((s < 0) | (s > 1)).sum())
    elif col in nonneg_cols:
        n_bad = int((s < 0).sum())
    outlier_rows.append((col, float(s.min()), float(s.max()), n_extreme, n_bad))
outlier_df = pd.DataFrame(
    outlier_rows, columns=["column", "min", "max", "n_extreme_3IQR", "n_implausible"]
)
print(outlier_df.to_string(index=False))
outlier_df.to_csv(OUT_DIR / "outlier_report.csv", index=False)


# Step 6 - Merge strategy
print("\n" + "=" * 70)
print("STEP 6: MERGE STRATEGY - SKIPPED (single pre-merged file)")
print("=" * 70)
print("No separate soil/climate/crop files to merge. No lat/lon columns present.")

# Step 7 - Model-ready table
print("\n" + "=" * 70)
print("STEP 7: MODEL-READY TABLE")
print("=" * 70)

# --- Soil colour normalisation
# Typos / spelling variants -> canonical name. Anything after ';' is a soil-type
# annotation (e.g. "red;luvisols"), not a colour, and is dropped.
SOIL_COLOR_MAP = {
    "redish brown": "reddish brown",
    "reddis brown": "reddish brown",
    "reddish broown": "reddish brown",
    "redishbrown": "reddish brown",
    "red brown": "reddish brown",
    "reddish": "reddish brown",
    "darkbrown": "dark brown",
    "grayish brown (gb)": "grayish brown",
    "dark greyish brown": "dark grayish brown",
    "dark grayish": "dark grayish brown",
    "replacement of inaccessible target red": "red",
    "light red": "red",
    "dark red": "red",
    "lihgtish brown": "other",   # ambiguous typo
    "perl brown": "other",       # ambiguous typo
}


def normalize_soilcolor(value) -> str:
    if pd.isna(value):
        return "other"
    s = str(value).strip().lower().split(";")[0].strip()
    return SOIL_COLOR_MAP.get(s, s)


raw_colors = df["Soilcolor"].astype("string").str.strip().str.lower()
df["Soilcolor"] = df["Soilcolor"].map(normalize_soilcolor)
color_counts = df["Soilcolor"].value_counts()
rare = color_counts[color_counts < MIN_COLOR_COUNT].index.difference(["other"])
df.loc[df["Soilcolor"].isin(rare), "Soilcolor"] = "other"
print(f"Soil colours: {raw_colors.nunique()} raw -> {df['Soilcolor'].nunique()} after "
      f"normalisation + collapsing categories with < {MIN_COLOR_COUNT} rows")
print(df["Soilcolor"].value_counts().to_string())

print(f"\nUnique crop labels: {df[CONFIG['crop_label']].nunique()} -> "
      f"{sorted(df[CONFIG['crop_label']].unique())}")

# --- Location IDs
# Rows sharing an identical climate vector come from the same location (the
# climate was fetched per lat/lon from NASA POWER). No real coordinates exist.
climate_key = df[CONFIG["climate_features"]].round(6).astype(str).agg("|".join, axis=1)
location_map = {k: i for i, k in enumerate(climate_key.unique())}
df["node_id"] = climate_key.map(location_map).astype(int)
n_locations = df["node_id"].nunique()
print(f"\nUnique locations (distinct climate vectors): {n_locations}")
print(df["node_id"].value_counts().sort_index().to_string())


# Step 8 - Feature & label preparation (split BEFORE fitting any transformer)

print("\n" + "=" * 70)
print("STEP 8: FEATURE & LABEL PREPARATION")
print("=" * 70)

label_enc = LabelEncoder()
df["crop_encoded"] = label_enc.fit_transform(df[CONFIG["crop_label"]])
label_names = label_enc.classes_.tolist()
y = df["crop_encoded"].values
node_ids = df["node_id"].values
n_classes = len(label_names)
print(f"Encoded labels ({n_classes}): {label_names}")


def group_split(groups, y, n_classes, seed, fracs, n_trials=5000):
    """Assign whole groups (locations) to train/val/test.

    Random search over group assignments. Hard constraint: every class appears in
    train and val/test are non-empty. Score = deviation from target sizes +
    deviation of each split's class distribution from the overall one.
    """
    rng = np.random.default_rng(seed)
    gids = np.unique(groups)
    counts = np.stack([np.bincount(y[groups == g], minlength=n_classes) for g in gids])
    sizes = counts.sum(1)
    total = sizes.sum()
    overall = counts.sum(0) / total
    cut1, cut2 = fracs[0], fracs[0] + fracs[1]

    best_score, best_assign = np.inf, None
    for _ in range(n_trials):
        assign = np.empty(len(gids), dtype=int)
        cum = 0
        for gi in rng.permutation(len(gids)):
            frac_before = cum / total
            assign[gi] = 0 if frac_before < cut1 else (1 if frac_before < cut2 else 2)
            cum += sizes[gi]

        split_counts = [counts[assign == s].sum(0) for s in range(3)]
        split_n = np.array([c.sum() for c in split_counts])
        if split_n[1] == 0 or split_n[2] == 0 or (split_counts[0] == 0).any():
            continue
        size_err = np.abs(split_n / total - np.array(fracs)).sum()
        dist_err = sum(0.5 * np.abs(c / n - overall).sum()
                       for c, n in zip(split_counts, split_n))
        missing = sum(int((split_counts[s] == 0).sum()) for s in (1, 2))
        score = 2 * size_err + dist_err + 0.1 * missing
        if score < best_score:
            best_score, best_assign = score, assign.copy()

    if best_assign is None:
        raise RuntimeError("No valid group split found; relax constraints.")
    gid_to_split = dict(zip(gids.tolist(), best_assign.tolist()))
    row_split = np.array([gid_to_split[g] for g in groups])
    return (np.where(row_split == 0)[0], np.where(row_split == 1)[0],
            np.where(row_split == 2)[0], gid_to_split)


location_split = None
if SPLIT_MODE == "group":
    train_idx, val_idx, test_idx, location_split = group_split(
        node_ids, y, n_classes, SEED, SPLIT_FRACS
    )
    names = {0: "train", 1: "val", 2: "test"}
    print("\nGROUP SPLIT (whole locations per split):")
    for s in range(3):
        locs = sorted(g for g, v in location_split.items() if v == s)
        print(f"  {names[s]:5s}: locations {locs}")
elif SPLIT_MODE == "random":
    print("\nWARNING: random row-level split - rows from the same location appear in "
          "train/val/test, so scores will be optimistic.")
    train_idx, temp_idx = train_test_split(
        np.arange(len(y)), test_size=0.3, random_state=SEED, stratify=y
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=SEED, stratify=y[temp_idx]
    )
else:
    raise ValueError("SPLIT_MODE must be 'group' or 'random'")

print(f"\nTrain: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
class_table = pd.DataFrame({
    "train": np.bincount(y[train_idx], minlength=n_classes),
    "val": np.bincount(y[val_idx], minlength=n_classes),
    "test": np.bincount(y[test_idx], minlength=n_classes),
}, index=label_names)
print(class_table.to_string())

soil_dummies = pd.get_dummies(df["Soilcolor"], prefix="soilcolor", dtype=float)
X_all = pd.concat([df[numeric_cols], soil_dummies], axis=1)
dummy_cols = soil_dummies.columns.tolist()

preprocessor = ColumnTransformer(
    [("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric_cols)],
    remainder="passthrough",
)
preprocessor.fit(X_all.iloc[train_idx])
X_scaled = preprocessor.transform(X_all).astype(np.float32)
feature_columns = numeric_cols + dummy_cols
print(f"\nNaN values in numeric features before imputation: {int(X_all[numeric_cols].isna().sum().sum())}")
print(f"Final feature matrix shape: {X_scaled.shape}")

joblib.dump(preprocessor, OUT_DIR / "preprocessor.joblib")
joblib.dump(label_enc, OUT_DIR / "label_encoder.joblib")
print(f"Saved: {OUT_DIR / 'preprocessor.joblib'}, {OUT_DIR / 'label_encoder.joblib'}")


# Step 9 - Graph construction
print("\n" + "=" * 70)
print("STEP 9: GRAPH CONSTRUCTION")
print("=" * 70)


def build_knn_edges_features(X, k=5):
    n = X.shape[0]
    k_eff = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean", algorithm="auto")
    nn.fit(X)
    neighbors = nn.kneighbors(return_distance=False)
    edges = set()
    for src, row in enumerate(neighbors):
        for dst in row:
            if src != dst:
                edges.add((src, int(dst)))
                edges.add((int(dst), src))
    return np.asarray(sorted(edges), dtype=np.int64).T


edge_index = build_knn_edges_features(X_scaled, k=K_NEIGHBORS)
src, dst = edge_index
split_of_row = np.empty(len(y), dtype=int)
split_of_row[train_idx], split_of_row[val_idx], split_of_row[test_idx] = 0, 1, 2

graph_stats = {
    "edge_label_homophily": float((y[src] == y[dst]).mean()),
    "edge_same_location_fraction": float((node_ids[src] == node_ids[dst]).mean()),
    "edge_cross_split_fraction": float((split_of_row[src] != split_of_row[dst]).mean()),
}
print(f"Edge index shape: {edge_index.shape}  (nodes={len(y)}, edges={edge_index.shape[1]})")
for k_, v_ in graph_stats.items():
    print(f"  {k_}: {v_:.3f}")

# Step 10 - Save artifacts
print("\n" + "=" * 70)
print("STEP 10: SAVE ARTIFACTS")
print("=" * 70)

split_name = np.array(["train", "val", "test"])[split_of_row]
merged = df.copy()
merged["split"] = split_name
merged.to_csv(OUT_DIR / "ethiopia_merged.csv", index=False)
print(f"Saved: {OUT_DIR / 'ethiopia_merged.csv'}  {merged.shape}")

locations = merged.groupby("node_id").agg(
    n_rows=("node_id", "size"),
    **{c: (c, "first") for c in CONFIG["climate_features"]},
).reset_index()
if location_split is not None:
    locations.insert(2, "split", locations["node_id"].map(
        {g: ["train", "val", "test"][v] for g, v in location_split.items()}))
locations.to_csv(OUT_DIR / "locations.csv", index=False)
print(f"Saved: {OUT_DIR / 'locations.csv'}  {locations.shape}")

SEASONS = {"W": "winter", "Sp": "spring", "Su": "summer", "Au": "autumn"}
CLIMATE_INFO = {
    "QV2M": ("g/kg", "specific humidity at 2 m"),
    "T2M_MAX": ("deg C", "max air temperature at 2 m"),
    "T2M_MIN": ("deg C", "min air temperature at 2 m"),
    "PRECTOTCORR": ("mm/day", "bias-corrected precipitation"),
    "WD10M": ("degrees", "wind direction at 10 m"),
    "GWETTOP": ("fraction 0-1", "surface soil wetness"),
    "CLOUD_AMT": ("%", "cloud amount"),
    "WS2M_RANGE": ("m/s", "wind speed range at 2 m"),
    "PS": ("kPa", "surface pressure"),
}
dict_rows = []
for c in CONFIG["soil_features"]:
    dict_rows.append((c, "soil", "UNVERIFIED - check Mendeley page", "soil property (ATA)", "numeric"))
for c in CONFIG["climate_features"]:
    base, _, season = c.partition("-")
    unit, desc = CLIMATE_INFO[base]
    if season:
        desc = f"{desc}, {SEASONS[season]} mean"
    dict_rows.append((c, "climate (NASA POWER)", unit + " (NASA POWER default; confirm)", desc, "numeric"))
for c in dummy_cols:
    dict_rows.append((c, "soil colour", "0/1", "one-hot of normalised soil colour", "binary"))
pd.DataFrame(dict_rows, columns=["column", "group", "unit", "description", "type"]).to_csv(
    OUT_DIR / "data_dictionary.csv", index=False)
print(f"Saved: {OUT_DIR / 'data_dictionary.csv'}, {OUT_DIR / 'outlier_report.csv'}")

np.save(OUT_DIR / "features.npy", X_scaled)
np.save(OUT_DIR / "labels.npy", y)
np.save(OUT_DIR / "edge_index.npy", edge_index)
np.save(OUT_DIR / "node_id.npy", node_ids)
np.save(OUT_DIR / "train_idx.npy", train_idx)
np.save(OUT_DIR / "val_idx.npy", val_idx)
np.save(OUT_DIR / "test_idx.npy", test_idx)

meta = {
    "num_samples": int(len(y)),
    "num_features": int(X_scaled.shape[1]),
    "num_classes": int(n_classes),
    "label_names": label_names,
    "feature_columns": feature_columns,
    "numeric_columns_scaled": numeric_cols,
    "onehot_columns_unscaled": dummy_cols,
    "imputation": "median (train only)",
    "scaling": "StandardScaler on numeric columns (train only)",
    "split_mode": SPLIT_MODE,
    "location_split": ({str(k): ["train", "val", "test"][v] for k, v in location_split.items()}
                       if location_split else None),
    "k_neighbors": K_NEIGHBORS,
    "graph_type": "row-level kNN in standardised feature space (no coordinates available)",
    "num_edges": int(edge_index.shape[1]),
    "graph_stats": graph_stats,
    "num_locations": int(n_locations),
    "train_size": int(len(train_idx)),
    "val_size": int(len(val_idx)),
    "test_size": int(len(test_idx)),
    "soil_color_min_count": MIN_COLOR_COUNT,
    "source": "Mendeley Data DOI 10.17632/8v757rr4st.1",
    "licence": "CC BY-NC-ND 4.0",
}
with open(OUT_DIR / "metadata.json", "w") as f:
    json.dump(meta, f, indent=2)

for name, arr in [("features.npy", X_scaled), ("labels.npy", y),
                  ("edge_index.npy", edge_index), ("node_id.npy", node_ids)]:
    print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")


# Step 11 - Validation checklist
print("\n" + "=" * 70)
print("STEP 11: VALIDATION CHECKLIST")
print("=" * 70)

sets = [set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())]
edge_set = set(zip(src.tolist(), dst.tolist()))
loc_sets = [set(node_ids[i].tolist()) for i in (train_idx, val_idx, test_idx)]
train_num = X_scaled[train_idx][:, :len(numeric_cols)]

checks = {
    "Row count == source rows minus null-label rows": len(merged) == len(pd.read_csv(path)) - (n_before - len(df)),
    "No NaN/inf in feature matrix": bool(np.isfinite(X_scaled).all()),
    "Crop labels normalised / no null labels": merged[CONFIG["crop_label"]].isna().sum() == 0,
    "Soil colours normalised (no typo variants left)":
        not (set(merged["Soilcolor"]) & {"reddis brown", "redish brown", "darkbrown", "reddish broown"}),
    "Splits disjoint": not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]),
    "Splits cover all rows": sum(len(s) for s in sets) == len(y),
    "All classes present in train": len(np.unique(y[train_idx])) == n_classes,
    "No location overlap across splits":
        (SPLIT_MODE != "group") or not (loc_sets[0] & loc_sets[1] or loc_sets[0] & loc_sets[2] or loc_sets[1] & loc_sets[2]),
    "Scaler fitted on train only (train mean ~ 0)": bool(np.abs(train_num.mean(0)).max() < 1e-3),
    "Edge indices in range": int(edge_index.max()) < len(y) and int(edge_index.min()) >= 0,
    "No self-loops": bool((src != dst).all()),
    "Edges symmetric": all((d, s) in edge_set for s, d in edge_set),
    "No yield column inferred": "yield" not in merged.columns,
    "Source & licence recorded": meta["source"] != "" and meta["licence"] != "",
}
for item, status in checks.items():
    print(f"  [{'OK' if status else 'FAIL'}] {item}")
if not all(checks.values()):
    raise SystemExit("Validation failed - see above.")

print("\nNOTES:")
print("  - No coordinates exist: the graph is feature-space kNN, not geographic.")
print("  - Soil-property units are not documented in the source files; verify before reporting.")
print("\nPreprocessing complete. Artifacts saved to:", OUT_DIR.resolve())
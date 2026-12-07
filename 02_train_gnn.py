from pathlib import Path
import itertools
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import NearestNeighbors

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
USE_CLASS_WEIGHTS = True
TUNE = True
GRID = {"hidden": [32, 64, 128], "dropout": [0.3, 0.5], "lr": [0.01], "weight_decay": [5e-4, 5e-3]}
DEFAULT_HP = {"hidden": 32, "dropout": 0.3, "lr": 0.01, "weight_decay": 5e-4}
EPOCHS = 300
PATIENCE = 30
SOIL_NUMERIC = ["Ph", "K", "P", "N", "Zn", "S"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load processed artifacts
x_np = np.load(DATA_DIR / "features.npy")
y_np = np.load(DATA_DIR / "labels.npy")
edge_np = np.load(DATA_DIR / "edge_index.npy")
node_ids = np.load(DATA_DIR / "node_id.npy")
train_idx = np.load(DATA_DIR / "train_idx.npy")
val_idx = np.load(DATA_DIR / "val_idx.npy")
test_idx = np.load(DATA_DIR / "test_idx.npy")
with open(DATA_DIR / "metadata.json", encoding="utf-8") as f:
    meta = json.load(f)

class_names = meta["label_names"]
feature_names = meta["feature_columns"]
num_classes = len(class_names)
n = len(y_np)

# 3. Validate inputs
assert x_np.shape[0] == n and x_np.shape[1] == len(feature_names)
assert edge_np.ndim == 2 and edge_np.shape[0] == 2
assert edge_np.min() >= 0 and edge_np.max() < n
assert not (set(train_idx) & set(val_idx) or set(train_idx) & set(test_idx) or set(val_idx) & set(test_idx))
assert len(train_idx) + len(val_idx) + len(test_idx) == n
print(f"Device: {device}")
print(f"Nodes: {n} | Edges: {edge_np.shape[1]} | Features: {x_np.shape[1]} | Classes: {num_classes}")
print(f"Split mode: {meta['split_mode']} | Train/Val/Test: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")


# 4. Tensors, soil graph, class weights
def build_knn_edges(X, k):
    nn_ = NearestNeighbors(n_neighbors=min(k + 1, len(X)), metric="euclidean").fit(X)
    neighbors = nn_.kneighbors(return_distance=False)
    edges = set()
    for src, row in enumerate(neighbors):
        for dst in row:
            if src != dst:
                edges.add((src, int(dst)))
                edges.add((int(dst), src))
    return np.asarray(sorted(edges), dtype=np.int64).T


split_of_row = np.empty(n, dtype=int)
split_of_row[train_idx], split_of_row[val_idx], split_of_row[test_idx] = 0, 1, 2


def graph_stats(ei):
    s, d = ei
    return {"edges": int(ei.shape[1]),
            "label_homophily": round(float((y_np[s] == y_np[d]).mean()), 3),
            "same_location": round(float((node_ids[s] == node_ids[d]).mean()), 3),
            "cross_split": round(float((split_of_row[s] != split_of_row[d]).mean()), 3)}


soil_cols = [i for i, f in enumerate(feature_names) if f in SOIL_NUMERIC or f.startswith("soilcolor_")]
soil_edge_np = build_knn_edges(x_np[:, soil_cols], meta["k_neighbors"])
stats_feature = graph_stats(edge_np)
stats_soil = graph_stats(soil_edge_np)
print(f"Feature graph: {stats_feature}")
print(f"Soil graph:    {stats_soil}")

x = torch.tensor(x_np, dtype=torch.float32, device=device)
y = torch.tensor(y_np, dtype=torch.long, device=device)
ei_feature = torch.tensor(edge_np, dtype=torch.long, device=device)
ei_soil = torch.tensor(soil_edge_np, dtype=torch.long, device=device)
train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
val_t = torch.tensor(val_idx, dtype=torch.long, device=device)
test_t = torch.tensor(test_idx, dtype=torch.long, device=device)
y_val = y_np[val_idx]
y_test = y_np[test_idx]

train_counts = np.bincount(y_np[train_idx], minlength=num_classes).astype(float)
cw = np.where(train_counts > 0, (train_counts.sum() / (num_classes * np.maximum(train_counts, 1))) ** 0.5, 0.0)
class_weight_t = torch.tensor(cw, dtype=torch.float32, device=device) if USE_CLASS_WEIGHTS else None


# 5. Models
class CropGCN(nn.Module):
    def __init__(self, in_channels, hidden, n_classes, dropout):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.classifier = nn.Linear(hidden, n_classes)
        self.dropout = dropout

    def forward(self, x, edge_index, return_emb=False):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, edge_index))
        out = self.classifier(h)
        return (out, h) if return_emb else out


class CropMLP(nn.Module):
    def __init__(self, in_channels, hidden, n_classes, dropout):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.classifier = nn.Linear(hidden, n_classes)
        self.dropout = dropout

    def forward(self, x, edge_index=None, return_emb=False):
        h = F.relu(self.fc1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.fc2(h))
        out = self.classifier(h)
        return (out, h) if return_emb else out


SPECS = {
    "MLP": ("mlp", ei_feature),
    "GCN": ("gcn", ei_feature),
    "GCN (soil graph)": ("gcn", ei_soil),
}
GNN_NAMES = ["GCN", "GCN (soil graph)"]


def make_model(kind, hp):
    cls = CropGCN if kind == "gcn" else CropMLP
    return cls(x.shape[1], hp["hidden"], num_classes, hp["dropout"]).to(device)


# 6. Metrics and training helpers
def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def train_model(model, ei, lr, weight_decay):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_f1, best_state, wait = -1.0, None, 0
    history = {"loss": [], "val_f1": []}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x, ei)[train_t], y[train_t], weight=class_weight_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(x, ei)[val_t].argmax(dim=1).cpu().numpy()
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        history["loss"].append(loss.item())
        history["val_f1"].append(val_f1)

        if val_f1 > best_f1:
            best_f1, wait = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    history["best_epoch"] = int(np.argmax(history["val_f1"])) + 1
    history["best_val_f1"] = float(best_f1)
    return model, history


def predict_test(model, ei):
    model.eval()
    with torch.no_grad():
        return model(x, ei)[test_t].argmax(dim=1).cpu().numpy()


# 7. Hyperparameter search (validation macro-F1)
best_hp = {}
tuning_rows = []
for name, (kind, ei) in SPECS.items():
    if not TUNE:
        best_hp[name] = dict(DEFAULT_HP)
        continue
    best_score = -1.0
    for combo in itertools.product(*GRID.values()):
        hp = dict(zip(GRID.keys(), combo))
        torch.manual_seed(SEEDS[0])
        _, hist = train_model(make_model(kind, hp), ei, hp["lr"], hp["weight_decay"])
        tuning_rows.append({"model": name, **hp, "best_epoch": hist["best_epoch"],
                            "val_macro_f1": hist["best_val_f1"]})
        if hist["best_val_f1"] > best_score:
            best_score, best_hp[name] = hist["best_val_f1"], hp
    print(f"Tuned {name}: {best_hp[name]} | val macro-F1 {best_score:.4f}")
if tuning_rows:
    pd.DataFrame(tuning_rows).to_csv(RESULTS_DIR / "tuning_results.csv", index=False)

# 8. Final runs over seeds
records = []
first = {}
for i, seed in enumerate(SEEDS):
    line = f"seed {seed}"
    for name, (kind, ei) in SPECS.items():
        hp = best_hp[name]
        torch.manual_seed(seed)
        model, hist = train_model(make_model(kind, hp), ei, hp["lr"], hp["weight_decay"])
        pred = predict_test(model, ei)
        rec = {"model": name, "seed": seed, **compute_metrics(y_test, pred)}
        records.append(rec)
        line += f" | {name} {rec['macro_f1']:.3f}"
        if i == 0:
            first[name] = {"model": model, "hist": hist, "pred": pred, "ei": ei}

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    rf.fit(x_np[train_idx], y_np[train_idx])
    rf_pred = rf.predict(x_np[test_idx])
    records.append({"model": "Random Forest", "seed": seed, **compute_metrics(y_test, rf_pred)})
    line += f" | RF {records[-1]['macro_f1']:.3f}"
    if i == 0:
        first["Random Forest"] = {"model": rf, "pred": rf_pred}
    print(line + "  (macro-F1)")

majority = DummyClassifier(strategy="most_frequent").fit(x_np[train_idx], y_np[train_idx])
maj_pred = majority.predict(x_np[test_idx])
for seed in SEEDS:
    records.append({"model": "Majority", "seed": seed, **compute_metrics(y_test, maj_pred)})

# 9. Aggregate results
metric_cols = ["accuracy", "macro_f1", "weighted_f1"]
order = ["Majority", "Random Forest", "MLP", "GCN", "GCN (soil graph)"]
df_rec = pd.DataFrame(records)
df_rec.to_csv(RESULTS_DIR / "metrics_by_seed.csv", index=False)
mean_df = df_rec.groupby("model")[metric_cols].mean().reindex(order)
std_df = df_rec.groupby("model")[metric_cols].std().fillna(0).reindex(order)
summary = mean_df.round(4).astype(str) + " ± " + std_df.round(4).astype(str)
summary.to_csv(RESULTS_DIR / "summary_mean_std.csv")

best_gnn = max(GNN_NAMES, key=lambda m: mean_df.loc[m, "macro_f1"])
gnn_model, gnn_ei, gnn_pred = first[best_gnn]["model"], first[best_gnn]["ei"], first[best_gnn]["pred"]
rf1, rf_pred1 = first["Random Forest"]["model"], first["Random Forest"]["pred"]
mlp_pred1 = first["MLP"]["pred"]
labels_all = np.arange(num_classes)
cm = confusion_matrix(y_test, gnn_pred, labels=labels_all)
pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(RESULTS_DIR / "confusion_matrix_gnn.csv")
report_gnn = classification_report(y_test, gnn_pred, labels=labels_all,
                                   target_names=class_names, zero_division=0)
report_rf = classification_report(y_test, rf_pred1, labels=labels_all,
                                  target_names=class_names, zero_division=0)
test_support = np.bincount(y_test, minlength=num_classes)
print(f"Best GNN variant (mean test macro-F1): {best_gnn}")

# 10. Save model
torch.save(gnn_model.state_dict(), MODEL_DIR / "crop_gnn.pt")
with open(MODEL_DIR / "crop_gnn_config.json", "w", encoding="utf-8") as f:
    json.dump({"variant": best_gnn, "hyperparameters": best_hp[best_gnn],
               "in_channels": int(x.shape[1]), "num_classes": num_classes, "seed": SEEDS[0],
               "class_names": class_names, "feature_columns": feature_names}, f, indent=2)

# 11. Plot: training curves
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name in SPECS:
    hist = first[name]["hist"]
    ax[0].plot(hist["loss"], label=name)
    ax[1].plot(hist["val_f1"], label=name)
ax[0].set(title="Training loss", xlabel="Epoch",
          ylabel="Weighted cross-entropy" if USE_CLASS_WEIGHTS else "Cross-entropy")
ax[1].set(title="Validation macro-F1", xlabel="Epoch", ylabel="Macro-F1")
ax[0].legend()
ax[1].legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "training_curves.png", dpi=150)
plt.close(fig)

# 12. Plot: confusion matrix
row_sums = cm.sum(axis=1, keepdims=True)
cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(labels_all)
ax.set_yticks(labels_all)
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
for r in range(num_classes):
    for c in range(num_classes):
        if cm[r, c] > 0:
            ax.text(c, r, cm[r, c], ha="center", va="center",
                    color="white" if cm_norm[r, c] > 0.5 else "black", fontsize=8)
ax.set(xlabel="Predicted", ylabel="True",
       title=f"{best_gnn} confusion matrix (test; colour = row-normalised)")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "confusion_matrix_gnn.png", dpi=150)
plt.close(fig)

# 13. Plot: model comparison
fig, ax = plt.subplots(figsize=(10, 4.8))
width = 0.16
xpos = np.arange(len(metric_cols))
for k, m in enumerate(order):
    ax.bar(xpos + (k - 2) * width, mean_df.loc[m], width, yerr=std_df.loc[m], capsize=3, label=m)
ax.set_xticks(xpos)
ax.set_xticklabels(["Accuracy", "Macro-F1", "Weighted-F1"])
ax.set(ylim=(0, 1), ylabel="Score", title=f"Test performance (mean ± std over {len(SEEDS)} seeds)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
plt.close(fig)

# 14. Plot: per-class F1
f1_gnn = f1_score(y_test, gnn_pred, labels=labels_all, average=None, zero_division=0)
f1_rf = f1_score(y_test, rf_pred1, labels=labels_all, average=None, zero_division=0)
f1_mlp = f1_score(y_test, mlp_pred1, labels=labels_all, average=None, zero_division=0)
fig, ax = plt.subplots(figsize=(9, 6))
ypos = np.arange(num_classes)
h = 0.27
ax.barh(ypos - h, f1_gnn, h, label=best_gnn)
ax.barh(ypos, f1_mlp, h, label="MLP")
ax.barh(ypos + h, f1_rf, h, label="Random Forest")
ax.set_yticks(ypos)
ax.set_yticklabels([f"{c} (n={s})" for c, s in zip(class_names, test_support)])
ax.invert_yaxis()
ax.set(xlim=(0, 1), xlabel="F1", title=f"Per-class test F1 (seed {SEEDS[0]})")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "per_class_f1.png", dpi=150)
plt.close(fig)

# 15. Plot: Random Forest feature importance
imp = pd.Series(rf1.feature_importances_, index=feature_names).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(imp.index[::-1], imp.values[::-1])
ax.set(xlabel="Importance", title="Random Forest top-15 features")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "rf_feature_importance.png", dpi=150)
plt.close(fig)

# 16. Plot: GNN embeddings (PCA)
gnn_model.eval()
with torch.no_grad():
    _, emb = gnn_model(x, gnn_ei, return_emb=True)
emb2d = PCA(n_components=2, random_state=SEEDS[0]).fit_transform(emb.cpu().numpy())
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
cmap_c = plt.get_cmap("tab20", num_classes)
for c in range(num_classes):
    m = y_np == c
    ax[0].scatter(emb2d[m, 0], emb2d[m, 1], s=6, alpha=0.6, color=cmap_c(c), label=class_names[c])
ax[0].set_title(f"{best_gnn} hidden embeddings by crop")
ax[0].legend(markerscale=2, fontsize=7, ncol=2)
sc = ax[1].scatter(emb2d[:, 0], emb2d[:, 1], s=6, alpha=0.6, c=node_ids, cmap="tab20")
ax[1].set_title(f"{best_gnn} hidden embeddings by location")
fig.colorbar(sc, ax=ax[1], label="location id")
for a in ax:
    a.set(xlabel="PC1", ylabel="PC2")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "gnn_embeddings_pca.png", dpi=150)
plt.close(fig)

# 17. Plot: class distribution per split
dist = pd.DataFrame({
    "train": np.bincount(y_np[train_idx], minlength=num_classes),
    "val": np.bincount(y_np[val_idx], minlength=num_classes),
    "test": np.bincount(y_np[test_idx], minlength=num_classes),
}, index=class_names)
ax = dist.plot(kind="bar", stacked=True, figsize=(9, 4.5))
ax.set(title="Class distribution per split", ylabel="Rows")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "class_distribution_by_split.png", dpi=150)
plt.close()

# 18. Write results file
L = []
L.append("CROP-TYPE GNN RESULTS")
L.append("=" * 70)
L.append(f"Nodes: {n} | Features: {x_np.shape[1]} | Classes: {num_classes}")
L.append(f"Split mode: {meta['split_mode']} | Train/Val/Test: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
if meta.get("location_split"):
    for s in ("train", "val", "test"):
        locs = sorted(int(k) for k, v in meta["location_split"].items() if v == s)
        L.append(f"  {s} locations: {locs}")
L.append(f"Feature graph (all features, k={meta['k_neighbors']}): {stats_feature}")
L.append(f"Soil graph (soil features only, k={meta['k_neighbors']}): {stats_soil}")
L.append(f"Class-weighted loss: {USE_CLASS_WEIGHTS} | Hyperparameter search: {TUNE} | seeds={SEEDS}")
L.append("Best hyperparameters (validation macro-F1):")
for name, hp in best_hp.items():
    L.append(f"  {name}: {hp}")
L.append("Setup: transductive (all nodes and edges visible in training; val/test labels withheld).")
L.append("")
L.append(f"TEST METRICS (mean ± std over {len(SEEDS)} seeds)")
L.append("-" * 70)
L.append(summary.to_string())
L.append("")
L.append(f"Best GNN variant by mean test macro-F1: {best_gnn}")
L.append("")
L.append(f"{best_gnn} per-class report (seed {SEEDS[0]}; best epoch "
         f"{first[best_gnn]['hist']['best_epoch']}, val macro-F1 {first[best_gnn]['hist']['best_val_f1']:.4f})")
L.append("-" * 70)
L.append(report_gnn)
L.append(f"Random Forest per-class report (seed {SEEDS[0]})")
L.append("-" * 70)
L.append(report_rf)
L.append("NOTES")
L.append("-" * 70)
L.append("Graphs are feature-space kNN (no coordinates in the source data), not geographic.")
L.append("Only 16 locations exist; climate features are constant within a location.")
L.append("Validation is a single location, so hyperparameter selection is noisy.")
L.append("Classes with test support below 5 give unreliable per-class F1.")
L.append("Crop classification is not agronomic optimality.")
L.append("Dataset: Mendeley Data DOI 10.17632/8v757rr4st.1 (CC BY-NC-ND 4.0).")
text = "\n".join(L)
with open(RESULTS_DIR / "results_summary.txt", "w", encoding="utf-8") as f:
    f.write(text)

print("\n" + text)
print("\nSaved to:", RESULTS_DIR.resolve())

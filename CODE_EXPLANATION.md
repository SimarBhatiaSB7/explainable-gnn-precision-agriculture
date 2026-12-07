# What Does `visualize_project.py` Do? (Explained in Simple Words)

## 1. The Big Picture: What Is This Project About?

Imagine a farmer brings in a sample of dirt from their field. We test that dirt in a lab to find out its **nutrients** (like nitrogen, phosphorus, potassium, and pH) and we also look up the local **seasonal weather** (temperature, rainfall, and humidity throughout the year). 

Based on those numbers, our Machine Learning (AI) model tries to answer a practical farming question:
> **"Which crop should be planted in this soil and climate to get the best result?"**

---

## 2. What Does `visualize_project.py` Do?

Think of `visualize_project.py` as an **automated researcher, auditor, and photographer** for the whole project.

Instead of just printing a few numbers on a screen, this script:
1. **Reads all project files**: It opens the raw farm records ([`data/crops.csv`](file:///c:/Projects/MTech%20Projects/Machine%20Learning%20Theory%20-%20Project/data/crops.csv)), the earlier baseline results ([`results/`](file:///c:/Projects/MTech%20Projects/Machine%20Learning%20Theory%20-%20Project/results/)), and the new improved models ([`results_v2/`](file:///c:/Projects/MTech%20Projects/Machine%20Learning%20Theory%20-%20Project/results_v2/)).
2. **Never makes up (fabricates) numbers**: Every single dot, bar, and curve comes from real measurements or real model predictions.
3. **Never crashes if something is missing**: If one file or column is absent, it skips that specific graph gracefully and keeps generating everything else.
4. **Draws 40 distinct, high-quality graphs**: Each graph is saved twice—once as a sharp **300-DPI PNG image** (great for presentations and docs) and once as a crisp vector **PDF** (great for zooming in or printing in research papers).
5. **Organizes everything neatly**: It sorts the 40 figures into 6 folders and builds a master catalog ([`INDEX.md`](file:///c:/Projects/MTech%20Projects/Machine%20Learning%20Theory%20-%20Project/results_v2/visualizations/INDEX.md)) describing every single picture.

---

## 3. The 6 Story Chapters Told by the Graphs

The 40 graphs are divided into 6 organized folders under [`results_v2/visualizations/`](file:///c:/Projects/MTech%20Projects/Machine%20Learning%20Theory%20-%20Project/results_v2/visualizations/):

```
results_v2/visualizations/
├── 01_eda/                   <-- Getting to know the raw data
├── 02_model_evaluation/      <-- Grading the AI's exam
├── 03_explainability/        <-- Opening the AI's black box
├── 04_research_analysis/     <-- Scientific honesty & leakage checks
├── 05_agricultural_insights/ <-- Farming rules discovered from data
├── 06_gnn_structure/         <-- Peeking inside the Graph AI
└── INDEX.md                  <-- The master table of contents
```

Here is what each folder does in plain English:

---

### Folder 01: `01_eda/` — "Getting to Know the Raw Data"
Before building or judging AI models, we have to look at the raw data to see what we are dealing with.

* **Crop Imbalance (Plot 01)**: Shows that our dataset is heavily biased. Over **32%** of all records are **Teff**, while rare crops like **Fallow** and **Red Pepper** have fewer than 30 examples. If a model simply guessed "Teff" all the time, it would look 32% accurate while being totally useless for other crops!
* **Soil & Climate Shapes (Plots 02–06)**: Histograms and violin curves showing the spread of soil pH, nitrogen, potassium, temperature, and rain across all seasons. For example, it reveals that some fields have extreme spikes in potassium.
* **Correlations (Plots 07–08)**: Heatmaps that show which measurements go together (like summer heat and humidity) and which are completely independent.
* **Pairplots & Outliers (Plots 09–10)**: Scatter plots and outlier meters ($|z| > 3$) that pinpoint unusual, extreme soil samples so we aren't surprised by weird data points.

---

### Folder 02: `02_model_evaluation/` — "Grading the AI's Exam"
How well does our trained model actually perform when tested on brand-new, unseen farms?

* **Confusion Matrix (Plot 11)**: A grid that shows where the model gets confused. For example, it often mixes up **Barley** and **Wheat** because their soil and climate requirements are very similar.
* **Per-Class Report Card (Plot 12)**: Shows Precision, Recall, and F1 score for each of the 12 crops. It reveals the honest truth: the model does decently on common crops (Teff, Maize), but struggles on rare crops that had very few training examples.
* **ROC & Precision-Recall Curves (Plots 13–14)**: Standard curves showing how well the AI separates each crop from all others.
* **Honest Confidence / Calibration (Plot 15)**: If the- AI says "I am 90% sure this field should grow Teff," is it actually right 90% of the time? Raw neural networks are often overconfident. This graph proves our **temperature calibration** fixed that problem.
* **Abstention Curve (Plot 16)**: Demonstrates the model's ability to say **"I don't know"**. If the model only makes a recommendation when it is confident and the soil looks like farms it has seen before, its error rate drops dramatically from 67% down to under 20%!
* **Model Shootouts (Plots 17–18)**: Side-by-side bar charts comparing all model types (Decision Trees, Random Forests, Neural Networks, and Graph Attention Networks).

---

### Folder 03: `03_explainability/` — "Opening the AI's Black Box"
Farmers and agronomists won't trust an AI unless they understand *why* it made a recommendation.

* **Top Feature Drivers (Plot 19)**: Tests what happens if we scramble one feature at a time. The features that cause the biggest drop in accuracy are the ones the AI pays the most attention to: **Soil Color**, **Potassium (K)**, and **Summer Rain**.
* **Soil vs. Weather (Plot 20)**: Groups the features into big categories to show whether the model cares more about the dirt under the plant or the weather in the sky.
* **Crop-by-Crop Sensitivity (Plot 21)**: Shows that different crops care about different things. For example, some crops are sensitive to soil acidity (pH), while others only care about rainfall.
* **Individual Farm Waterfall (Plot 22)**: Takes one single farm and shows a step-by-step breakdown: "+12% chance of Maize because of high nitrogen, but -5% because of low rainfall."
* **Neighbor Distances (Plot 23)**: Shows how close or far the query farm is from the nearest reference farms in our database.

---

### Folder 04: `04_research_analysis/` — "Scientific Honesty & Leakage Checks"
This is the scientific core of the project. It answers: *Did the model actually learn general biology, or was it just cheating?*

* **The Leakage Reality Check (Plot 26)**: In traditional machine learning, people randomly shuffle data into train and test sets. But neighboring farms have almost identical weather! Under a naive random split, models scored ~0.48 accuracy because they "cheated" by looking at adjacent fields. When we split by **geographic/climate clusters** (so the test farms are in completely different regions), scores dropped to ~0.32. This graph proves our evaluation is scientifically honest.
* **Bootstrap Forest Plots (Plots 24–25)**: Plots showing error bars (95% confidence intervals). If the error bar crosses zero, it means the improvement might just be random luck.
* **Run-to-Run Variance (Plot 27)**: Boxplots showing how scores bounce across 12 different test folds and seeds.
* **Speed vs. Accuracy Tradeoff (Plot 29)**: Compares training time against accuracy. It shows that fast tree models (like HistGradientBoosting) train in a few seconds and match or beat heavy neural networks that take minutes to train.

---

### Folder 05: `05_agricultural_insights/` — "Farming Rules Discovered from Data"
These plots translate machine learning patterns into practical agricultural knowledge.

* **Agro-Ecological Cluster Matrix (Plots 30–31)**: Heatmaps showing which crops actually grow in which climate zones. Some zones only ever produce 2 or 3 specific crops due to elevation and climate.
* **NPK Nutrient Balances (Plot 32)**: Scatter plots comparing Nitrogen vs. Phosphorus and Phosphorus vs. Potassium. Legumes (beans, peas) cluster in different nutrient zones compared to heavy cereal crops (maize, wheat).
* **Climate Envelopes (Plot 33)**: 2D weather contour maps showing the temperature and rainfall "sweet spot" for each crop.
* **Soil pH Tolerance (Plot 34)**: Boxplots showing which crops tolerate acidic soils (pH < 5.5, like potatoes) versus alkaline soils (pH > 7.5).
* **Soil Color Preferences (Plot 35)**: Shows what percentage of each crop is grown in black, red, or brown soils.

---

### Folder 06: `06_gnn_structure/` — "Peeking Inside the Graph Neural Network"
Our project includes a **Graph Attention Network (GNN)**, which connects farms together like people on a social network.

* **The Farm Network Graph (Plot 36)**: A visual network diagram (built with NetworkX) showing training farms as colored dots, with lines connecting farms that have similar soil and climate.
* **Edge Distance Decay (Plot 37)**: Shows how the GNN mathematically reduces the influence of neighbors that are too far away using an exponential penalty formula: $e^{-d}$.
* **Hub Nodes (Plot 38)**: Shows the "in-degree" distribution: which reference farms act as central "hubs" that frequently advise other farms.
* **Graph Homophily (Plot 39)**: Measures how often connected farms share the exact same crop. Under random splits, homophily was high; under held-out cluster splits, homophily dropped, explaining why GNNs struggled to beat tabular trees.
* **Architecture Flowchart (Plot 40)**: A clean diagram showing the entire journey of a soil sample from input -> scaler -> local encoder -> reference graph -> attention head -> calibration -> final recommendation.

---

## 4. How Do You Run the Code?

You can run the entire visualization engine anytime with this single command in PowerShell or terminal:

```powershell
.\.venv\Scripts\python visualize_project.py
```

### What happens when you run it?
1. It prints live progress messages: `[INFO] ✓ Generated: 01 Crop Distribution`, etc.
2. It creates the 6 subfolders under `results_v2/visualizations/`.
3. It saves all 40 `.png` files and 40 `.pdf` files.
4. It updates `results_v2/visualizations/INDEX.md` with links and explanations for every image.
5. It prints a final summary report showing `40 / 40` figures generated.

---

## 5. Summary Cheat Sheet

| Question | Answer |
|:---|:---|
| **What file was created?** | [`visualize_project.py`](file:///c:/Projects/MTech%20Projects/Machine%20Learning%20Theory%20-%20Project/visualize_project.py) |
| **Did we change existing project files?** | **No.** All original code and result CSVs remain 100% untouched. |
| **Where are the pictures saved?** | In [`results_v2/visualizations/`](file:///c:/Projects/MTech%20Projects/Machine%20Learning%20Theory%20-%20Project/results_v2/visualizations/) across 6 neat subfolders. |
| **How many graphs were made?** | **40 distinct topics**, producing **80 image files** (40 PNGs at 300 DPI + 40 PDFs). |
| **Where can I see the list of all images?** | Open [`results_v2/visualizations/INDEX.md`](file:///c:/Projects/MTech%20Projects/Machine%20Learning%20Theory%20-%20Project/results_v2/visualizations/INDEX.md). |

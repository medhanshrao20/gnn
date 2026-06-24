# Spatial-Temporal GNN Pipeline — Complete Implementation Blueprint

**Project:** Cross-Station Spatial Graph Neural Network for 13 Norwegian Offshore Weather Stations
**Extends:** `data_individual_gnn-main` (per-station feature-level GNN already built)
**New folder:** `spatial_analysis/` inside the same workspace root
**Document type:** Research-grade technical specification. No code generation — architecture and logic only.

---

## Table of Contents

1. Executive Summary
2. Complete System Architecture
3. End-to-End Workflow
4. Data Flow Diagram (ASCII)
5. Component Interaction Map
6. Module Breakdown
7. File and Folder Structure
8. Station Coordinates Reference File
9. Detailed Function-Level Responsibilities
10. Training / Processing / Execution Pipeline
11. Evaluation and Validation Pipeline
12. Configuration Management Strategy
13. Logging and Monitoring Strategy
14. Error Handling Strategy
15. Testing Strategy
16. Deployment Strategy
17. Risk Assessment
18. Reproducibility Requirements
19. Performance Considerations
20. Security Considerations
21. Step-by-Step Implementation Roadmap

---

## 1. Executive Summary

### What Has Already Been Built

The existing `data_individual_gnn-main` pipeline treats each of the 13 Norwegian offshore stations independently. Inside each station the **graph nodes are measurement features** (air_temperature, relative_humidity, wind_speed, dew_point_temperature, wind_from_direction), not stations. GAT and GraphSAGE models learn 8-dimensional embeddings for those feature nodes using a reconstruction autoencoder objective. Outputs include per-station graph files, embeddings, PCA/t-SNE/UMAP projections, and Markdown/JSON reports.

### What This Blueprint Adds

The new `spatial_analysis/` pipeline flips the graph: **each of the 13 stations becomes one node**. The graph structure is determined by real geographic distance (haversine, kilometres) and cross-station feature correlation (Pearson zero-lag and lagged). The system answers the questions:

- How does one station's weather influence another's over time?
- Which features propagate across space, and with what lag?
- Do geographically close stations cluster differently from climatically similar ones?

### Chosen Primary Model

**GraphSAGE with weighted mean aggregation** is the primary model, consistent with the existing pipeline's observed stability advantage over GAT. GAT runs in parallel as a comparison model once the GraphSAGE baseline is stable. A temporal extension path (T-GCN / DCRNN) is described but deferred to Phase 2.

### Five Core Artifacts Produced

| # | Artifact | Shape | Purpose |
|---|----------|-------|---------|
| 1 | Node feature matrix X | (13, 12) float32 tensor | GNN node input |
| 2 | Geographic distance matrix | (13, 13) pandas DataFrame | Edge construction |
| 3 | Cross-station correlation matrices | (13, 13) per feature + best-lag matrices | Edge weights |
| 4 | Edge index + edge weight tensors | (2, E) long + (E,) float32 | GNN graph structure |
| 5 | Trained station embeddings | (13, embedding_dim) | Clustering, downstream analysis |

---

## 2. Complete System Architecture

### 2.1 Architectural Layers

```
Layer 0 — Shared Raw Data
  data_individual_gnn-main/data/<STATION>/*.csv   (unchanged, read-only)
  spatial_analysis/data/raw/stations_coords.csv   (new, created once)

Layer 1 — Preprocessing (spatial_analysis/preprocessing/)
  features.py        → node_features.csv   (13 × 12)
  distance.py        → distance_matrix.csv (13 × 13)
  correlation.py     → correlation_*.csv, best_lag.csv, best_lag_strength.csv

Layer 2 — Graph Construction (spatial_analysis/graph/)
  spatial_graph.py   → station_graph_distance_knn.pt
                     → station_graph_correlation_knn.pt
                     → edge_list_distance_knn.csv
                     → edge_list_correlation_knn.csv

Layer 3 — GNN Models (spatial_analysis/gnn/)
  models.py          → GraphSAGEStationModel, GATStationModel classes
  trainer.py         → training loop, checkpoint saving, loss curves
  embeddings.py      → projection to PCA/t-SNE/UMAP

Layer 4 — Analysis (spatial_analysis/analysis/)
  clustering.py      → KMeans / hierarchical cluster assignments
  lag_analysis.py    → lag heatmaps, wind-bearing sanity check
  comparison.py      → compare distance-kNN vs correlation-kNN embeddings

Layer 5 — Visualization (spatial_analysis/visualization/)
  map_plot.py        → folium HTML map (stations + edges on real geography)
  embedding_plot.py  → 2D scatter of station embeddings
  heatmaps.py        → correlation/lag/distance heatmaps

Layer 6 — Reports (spatial_analysis/reports/)
  generator.py       → spatial_summary.md, spatial_summary.json
```

### 2.2 Integration With Existing Pipeline

The new `spatial_analysis/` folder sits **beside** `data_individual_gnn-main/` inside the workspace root. It reads:

- Raw CSV data from `data_individual_gnn-main/data/<STATION>/*.csv` (shared read-only path)
- Optionally: cleaned CSVs from `results/run_YYYYMMDD_HHMMSS/<STATION>/cleaned/cleaned.csv` if they exist, to reuse cleaning work

It does **not** modify any file inside `data_individual_gnn-main/`. All outputs go under `spatial_analysis/`.

---

## 3. End-to-End Workflow

### Stage 0 — One-time Setup
Create `spatial_analysis/data/raw/stations_coords.csv` with verified lat/long for all 13 stations (see Section 8). This file is the only external input not derivable from existing data.

### Stage 1 — Node Feature Extraction
Read cleaned station data (or raw CSVs if cleaned not available). For each station compute per-feature summary statistics. Output: `node_features.csv` (13 rows × 12 columns).

### Stage 2 — Geographic Distance Matrix
Read `stations_coords.csv`. Compute haversine pairwise distances for all 13×13 station pairs. Output: `distance_matrix.csv` (13×13, km, symmetric, zero diagonal).

### Stage 3 — Cross-Station Correlation
Align all station time series to a shared timestamp index (inner join per feature). Compute zero-lag Pearson correlation matrices (one per feature, shape 13×13). Compute lagged cross-correlation for each station pair and each feature (max_lag = 6 hourly steps). Save best lag and best-lag strength matrices. Output: `correlation_<feature>.csv`, `best_lag.csv`, `best_lag_strength.csv`.

### Stage 4 — Graph Construction (Two Variants)
**Variant A (distance-kNN):** For each station select k=3 nearest geographic neighbors from distance_matrix. Compute edge weight = exp(−d/200) × |mean_correlation_across_features|. Build undirected graph, add reverse edges. Convert to PyTorch Geometric Data object.

**Variant B (correlation-kNN):** For each station select k=3 neighbors with highest mean absolute correlation across features (from correlation matrices). Compute same edge_weight formula. Build undirected graph, add reverse edges. Convert to PyTorch Geometric Data object.

Both variants saved as `.pt` files and human-readable edge-list CSVs.

### Stage 5 — GNN Training (GraphSAGE primary, GAT comparison)
Load node_features.csv, standardize, convert to (13,12) float32 tensor. Train GraphSAGE unsupervised autoencoder on each graph variant. Train GAT on each graph variant (comparison). Save best-loss checkpoints, final embeddings CSVs, loss curves.

### Stage 6 — Embedding Analysis
Compute pairwise distances between station embeddings. Project to 2D via PCA, t-SNE, UMAP. Run KMeans (k=2,3,4) and hierarchical clustering on embeddings. Compare cluster assignments with geographic clusters and climate-similarity clusters from node_features.csv directly.

### Stage 7 — Lag and Bearing Analysis
For each station pair with a significant lag, compute bearing from source to destination. Compare bearing to the circular-mean wind_from_direction for the lag window. Flag pairs where bearing is within ±45° of prevailing wind direction (physically credible propagation).

### Stage 8 — Map Visualization
Plot all 13 stations as circles on a Folium map centered on the North Sea (approximately 62°N, 4°E). Draw polylines for every kNN edge. Line weight proportional to edge weight. Export as interactive HTML and as a static PNG (via matplotlib basemap or cartopy fallback).

### Stage 9 — Report Generation
Produce `spatial_summary.md` and `spatial_summary.json` with: graph density per variant, top-3 correlated station pairs per feature, physically credible lags, clustering results, embedding quality metrics, and links to visualization outputs.

---

## 4. Data Flow Diagram (ASCII)

```
data/raw/stations_coords.csv
         │
         ▼
  distance.py ──────────────────────────────────────────────┐
  → distance_matrix.csv (13×13)                             │
                                                            │
data_individual_gnn-main/data/<STATION>/*.csv               │
         │                                                  │
         ▼                                                  ▼
  features.py                               spatial_graph.py
  → node_features.csv (13×12)  ─────────▶  Variant A: distance-kNN
                                           station_graph_distance_knn.pt
  correlation.py                             (x: 13×12 tensor)
  → correlation_<feat>.csv (13×13)           (edge_index: 2×E long)
  → best_lag.csv (13×13)      ─────────▶    (edge_attr: E float32)
  → best_lag_strength.csv                 Variant B: correlation-kNN
                                           station_graph_corr_knn.pt
                                                  │
                                                  ▼
                                         gnn/trainer.py
                                         ┌──────────────────┐
                                         │ GraphSAGE (×2)   │
                                         │ GAT (×2)         │
                                         └──────────────────┘
                                                  │
                                    ┌─────────────┴─────────────┐
                                    ▼                           ▼
                           station_embeddings_               analysis/
                           <model>_<variant>.csv            clustering.py
                           (13 × embedding_dim)             lag_analysis.py
                                    │                       comparison.py
                                    ▼
                           visualization/        reports/
                           map_plot.py           generator.py
                           embedding_plot.py     → spatial_summary.md
                           heatmaps.py           → spatial_summary.json
```

---

## 5. Component Interaction Map

```
main_spatial.py (orchestrator)
  │
  ├── preprocessing/features.py
  │     reads: station CSV files or cleaned CSVs
  │     writes: data/processed/node_features.csv
  │     calls: no other spatial module
  │
  ├── preprocessing/distance.py
  │     reads: data/raw/stations_coords.csv
  │     writes: data/processed/distance_matrix.csv
  │     calls: no other spatial module
  │
  ├── preprocessing/correlation.py
  │     reads: station CSV files
  │     writes: data/processed/correlation_<feature>.csv (×5)
  │              data/processed/best_lag.csv
  │              data/processed/best_lag_strength.csv
  │     calls: no other spatial module
  │
  ├── graph/spatial_graph.py
  │     reads: node_features.csv, distance_matrix.csv,
  │            correlation_<feature>.csv, best_lag.csv
  │     writes: outputs/station_graph_distance_knn.pt
  │              outputs/station_graph_corr_knn.pt
  │              outputs/edge_list_distance_knn.csv
  │              outputs/edge_list_corr_knn.csv
  │     calls: torch, torch_geometric (or pure torch fallback)
  │
  ├── gnn/models.py
  │     reads: nothing (class definitions only)
  │     writes: nothing
  │     called by: gnn/trainer.py
  │
  ├── gnn/trainer.py
  │     reads: outputs/station_graph_*.pt,
  │            data/processed/node_features.csv
  │     writes: outputs/checkpoints/*.pt
  │              outputs/embeddings/*.csv
  │              outputs/loss_curves/*.csv
  │     calls: gnn/models.py
  │
  ├── gnn/embeddings.py
  │     reads: outputs/embeddings/*.csv
  │     writes: outputs/projections/*.csv (PCA/tSNE/UMAP coords)
  │     calls: sklearn, umap-learn
  │
  ├── analysis/clustering.py
  │     reads: outputs/embeddings/*.csv,
  │            data/processed/node_features.csv
  │     writes: outputs/analysis/cluster_assignments.csv
  │     calls: sklearn
  │
  ├── analysis/lag_analysis.py
  │     reads: data/processed/best_lag.csv,
  │            data/processed/best_lag_strength.csv,
  │            data/raw/stations_coords.csv
  │     writes: outputs/analysis/lag_bearing_check.csv
  │     calls: numpy (circular mean, arctan2)
  │
  ├── analysis/comparison.py
  │     reads: outputs/embeddings/*.csv (all variants/models)
  │     writes: outputs/analysis/embedding_comparison.csv
  │     calls: scipy.spatial.distance
  │
  ├── visualization/map_plot.py
  │     reads: data/raw/stations_coords.csv,
  │            outputs/edge_list_*.csv
  │     writes: outputs/visualizations/station_map_distance_knn.html
  │              outputs/visualizations/station_map_corr_knn.html
  │              outputs/visualizations/station_map_*.png
  │     calls: folium, matplotlib+cartopy (fallback)
  │
  ├── visualization/embedding_plot.py
  │     reads: outputs/projections/*.csv,
  │            data/raw/stations_coords.csv
  │     writes: outputs/visualizations/embedding_*.png
  │     calls: matplotlib
  │
  ├── visualization/heatmaps.py
  │     reads: data/processed/*.csv
  │     writes: outputs/visualizations/heatmap_*.png
  │     calls: seaborn, matplotlib
  │
  └── reports/generator.py
        reads: all outputs/*.csv and outputs/analysis/*.csv
        writes: outputs/reports/spatial_summary.md
                 outputs/reports/spatial_summary.json
        calls: no other spatial module
```

---

## 6. Module Breakdown

### 6.1 `preprocessing/features.py`

**Purpose:** Convert per-station multi-year time series into one fixed-length numeric vector per station (12 dimensions). These vectors become the node feature matrix X for the GNN.

**Inputs:**
- Per-station cleaned CSV files. Preferred source: `data_individual_gnn-main/results/<latest_run>/<STATION>/cleaned/cleaned.csv`. If not present, fallback to raw CSVs via the existing DataDiscoveryEngine and DataCleaner from the parent project.
- Feature list constant: `LINEAR_FEATURES = ["air_temperature", "relative_humidity", "wind_speed", "dew_point_temperature"]` (4 features, 2 stats each = 8 dimensions). `CIRCULAR_FEATURES = ["wind_from_direction"]` (1 feature, 2 circular stats = 2 dimensions). Total = 10 dimensions. Note: the PDF specifies 12; see 6.1.1 for the discrepancy resolution.

**Output:** `data/processed/node_features.csv` with 13 rows (stations) and 12 columns.

**6.1.1 Column Count Resolution**

The PDF (Section 2.2) states 12 features: 4 linear features × 2 stats (mean, std) = 8, plus 2 circular stats for wind direction = 10. The stated total is 12, which means 2 additional columns must come from wind_speed treated separately or from dew_point_temperature expanded. The correct interpretation: the 5th feature `dew_point_temperature` is also a linear feature. So:
- LINEAR_FEATURES = [air_temperature, relative_humidity, wind_speed, dew_point_temperature] → 4 × 2 = 8
- CIRCULAR_FEATURES = [wind_from_direction] → 1 × 2 = 2
- Total = 10.

For the shape to be (13, 12), add 2 more columns: **wind_speed_mean** and **wind_speed_std** are already counted, so the remaining 2 must come from including quantile features (e.g., wind_speed 10th/90th percentile) OR counting wind_from_direction as both sin_mean/cos_mean components (2 columns before converting to circular mean/std). **Resolution chosen for this blueprint:** use the following 12 columns exactly:
  1. air_temperature_mean
  2. air_temperature_std
  3. relative_humidity_mean
  4. relative_humidity_std
  5. wind_speed_mean
  6. wind_speed_std
  7. dew_point_temperature_mean
  8. dew_point_temperature_std
  9. wind_from_direction_circ_mean (degrees, circular mean)
  10. wind_from_direction_circ_std (degrees, circular std)
  11. wind_speed_p10 (10th percentile — distribution shape, robust to outliers)
  12. wind_speed_p90 (90th percentile)

This gives 12 interpretable, physically meaningful columns. Columns 11–12 are the "quantiles" alternative the PDF mentions as "useful addition."

**Internal Logic:**

Step 1: For each station name in the ordered station list (see Section 8), locate the cleaned CSV. Load into a pandas DataFrame. Verify the 5 expected feature columns are present. If any column is missing, fill with NaN and log a warning.

Step 2: Drop any row where the timestamp column is NaT or where all 5 feature values are NaN.

Step 3: For each of the 4 LINEAR_FEATURES: compute `df[feat].mean()` and `df[feat].std(ddof=1)`. For `wind_speed`: additionally compute `df["wind_speed"].quantile(0.10)` and `df["wind_speed"].quantile(0.90)`.

Step 4: For `wind_from_direction`: convert to radians → `rad = np.radians(df["wind_from_direction"].dropna())`. Circular mean: `np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360`. Circular std: let `R = np.sqrt(np.mean(np.cos(rad))**2 + np.mean(np.sin(rad))**2)`, then `np.degrees(np.sqrt(-2 * np.log(R)))`.

Step 5: Assemble the 12-element row dict keyed by station name. Append to a list. After all 13 stations: `pd.DataFrame(rows).set_index("station")`.

Step 6: Save to `data/processed/node_features.csv`.

**Validation:** Assert shape is exactly (13, 12). Assert no row is all-NaN. Assert circular mean values are in [0, 360). Assert circular std is non-negative. Assert wind_speed_p10 ≤ wind_speed_mean ≤ wind_speed_p90.

**Edge cases:** Station with fewer than 100 valid rows after cleaning → log a `WARN` and compute stats anyway; do not skip the station. If all values for a feature at a station are NaN → fill that feature's stats with 0.0 and set a flag in a companion `node_features_quality.csv` that records missingness reason.

**Failure case:** If a station folder is entirely missing → raise a `StationNotFoundError`, log it, and fill that station's row with zeros in `node_features.csv` with quality flag = "MISSING". Pipeline continues with the remaining 12 stations.

---

### 6.2 `preprocessing/distance.py`

**Purpose:** Build a symmetric 13×13 matrix of true geographic distances (km) between all station pairs using the haversine formula.

**Inputs:** `data/raw/stations_coords.csv` with columns: `station` (index), `latitude` (decimal degrees), `longitude` (decimal degrees).

**Output:** `data/processed/distance_matrix.csv` — 13×13 pandas DataFrame, index and columns = station names, values in km, diagonal = 0, symmetric.

**Internal Logic — Haversine:**

Given two points (lat1, lon1) and (lat2, lon2) in decimal degrees:
1. Convert all four to radians.
2. `dlat = lat2 - lat1`, `dlon = lon2 - lon1`.
3. `a = sin(dlat/2)^2 + cos(lat1) * cos(lat2) * sin(dlon/2)^2`.
4. `distance_km = 2 * 6371.0 * arcsin(sqrt(a))`.

This uses the mean Earth radius of 6371.0 km. Vincenty would differ by < 0.5% at these scales (distances range from roughly 50 km for the closest pair to ~800 km for the farthest); haversine is sufficient.

**Why not Euclidean on lat/lon:** Stations sit at 58–66°N where `cos(latitude) ≈ 0.47–0.53`. Raw longitude differences would over-represent east–west separation by roughly a factor of 2.

**Validation:** Assert diagonal is all zeros. Assert matrix is symmetric (max abs difference from its transpose < 1e-6 km). Assert all off-diagonal values > 0. Assert no NaN values. Assert maximum distance is physically plausible (< 2000 km; the North Sea + Norwegian Sea extent is under 1500 km).

**Edge case:** If two stations have identical coordinates, distance = 0. Log a warning but do not treat as an error.

---

### 6.3 `preprocessing/correlation.py`

**Purpose:** Compute per-feature pairwise cross-station correlation matrices (zero-lag Pearson) and lagged cross-correlation matrices (best lag and its strength) for all 13×13 station pairs.

**Inputs:** Station time series DataFrames loaded from cleaned CSVs, one DataFrame per station with datetime index and the 5 feature columns.

**Outputs:**
- `data/processed/correlation_air_temperature.csv` (13×13)
- `data/processed/correlation_relative_humidity.csv` (13×13)
- `data/processed/correlation_wind_speed.csv` (13×13)
- `data/processed/correlation_dew_point_temperature.csv` (13×13)
- `data/processed/correlation_wind_from_direction.csv` (13×13) — uses standard Pearson on sin/cos encoding, NOT circular correlation, because this feeds into edge weights where sign and magnitude are needed, and Pearson on Cartesian-encoded direction is the standard approach.
- `data/processed/best_lag.csv` (13×13) — matrix of best-lag values (integer, units = hourly measurement steps)
- `data/processed/best_lag_strength.csv` (13×13) — matrix of Pearson correlation at the best lag

**Internal Logic — Alignment:**

Before any cross-station computation, all station time series must share a common time index:

```
align_stations(station_dfs, feature):
    series = {name: df[feature] for name, df in station_dfs.items()}
    wide_df = pd.DataFrame(series)
    wide_df = wide_df.dropna()   # inner join on rows where ALL stations have data
    return wide_df
```

The inner join drops time steps where any station has NaN for that feature. For wind_from_direction, before alignment convert the raw degrees to (sin, cos) pair columns to enable Pearson. Store both; use the combined |r_sin| + |r_cos| / 2 as the direction correlation proxy in edge weight computations.

**Zero-lag Pearson:**

```
pairwise_correlation(aligned_df):
    return aligned_df.corr(method="pearson")    # shape (13, 13)
```

Note: `method="pearson"` is the default. Use `method="spearman"` as an optional robustness check saved separately as `correlation_spearman_<feature>.csv` but do NOT use Spearman for primary edge weights.

**Lagged Cross-Correlation:**

For each ordered pair (A, B) and each feature, compute correlations at lags −6 to +6 hourly steps (13 lag values per pair):

```
lagged_correlation(series_a, series_b, max_lag=6):
    results = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            a, b = series_a.iloc[:lag], series_b.iloc[-lag:]
        elif lag > 0:
            a, b = series_a.iloc[lag:], series_b.iloc[:-lag]
        else:
            a, b = series_a, series_b
        if len(a) > 1:
            results[lag] = np.corrcoef(a, b)[0, 1]
    return results
```

`best_lag(series_a, series_b, max_lag=6)`:
1. Call `lagged_correlation`.
2. Find the lag key with maximum absolute correlation value.
3. Return (best_lag_integer, correlation_at_best_lag).

The best_lag matrix is computed once averaged across all 5 features (or using only wind_speed and air_temperature as the most physically meaningful propagation indicators — both approaches saved separately).

**Lag semantics:** If `best_lag(A, B) = +3`, it means B's pattern appears 3 steps after A's — A leads B by 3 hours. This is directional evidence of propagation from A toward B.

**Bearing sanity check (computed here, used in analysis/lag_analysis.py):**

For each pair (A, B) with a statistically significant best lag (|correlation_at_best_lag| > 0.3):
```
bearing_deg(lat1, lon1, lat2, lon2):
    # convert to radians
    dlon = lon2 - lon1
    x = sin(dlon) * cos(lat2)
    y = cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dlon)
    return (degrees(arctan2(x, y)) + 360) % 360
```

Compare this bearing to the circular mean wind_from_direction during the lag window. Agreement within ±45° is physically credible.

**Validation:** All correlation matrices must have diagonal = 1.0 (within 1e-6). All correlation values must be in [−1, 1]. best_lag values must be integers in [−6, 6]. If the inner-joined aligned DataFrame has fewer than 50 shared rows, log a WARNING that correlation estimates are unreliable for that pair.

---

### 6.4 `graph/spatial_graph.py`

**Purpose:** Combine distance and correlation information into two PyTorch Geometric `Data` objects (one per graph variant) ready for GNN input.

**Inputs:**
- `data/processed/node_features.csv` (13×12)
- `data/processed/distance_matrix.csv` (13×13)
- `data/processed/correlation_<feature>.csv` (five 13×13 matrices)
- `data/processed/best_lag.csv` (13×13)
- `data/processed/best_lag_strength.csv` (13×13)
- `config_spatial.yaml`: `k_neighbors` (default 3), `scale_km` (default 200.0)

**Outputs:**
- `outputs/station_graph_distance_knn.pt` — PyTorch Geometric Data
- `outputs/station_graph_corr_knn.pt` — PyTorch Geometric Data
- `outputs/edge_list_distance_knn.csv`
- `outputs/edge_list_corr_knn.csv`

**Internal Logic — Preprocessing node features:**

Before converting to tensor, apply StandardScaler to node_features_df column-by-column:
```
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(node_features_df.values)   # shape (13, 12)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
```

Save the scaler's mean_ and scale_ to `data/processed/node_feature_scaler.json` for later inverse transform.

**Internal Logic — Mean correlation across features:**

Compute element-wise mean of the absolute values of all 5 correlation matrices:
```
mean_abs_corr_matrix = (|corr_air_temp| + |corr_rel_hum| + |corr_wind_speed| + |corr_dew_pt| + |corr_wind_dir|) / 5
```
Shape: (13, 13), values in [0, 1]. This is the "correlation strength" between any two stations.

**Internal Logic — kNN edge selection:**

For **Variant A (distance-kNN):** For each source station i, find the k=3 stations j (j ≠ i) with the **smallest** distance. Add directed edges i→j.

```
build_knn_graph(dist_matrix_df, k=3):
    edges = []
    for station in dist_matrix_df.index:
        neighbors = dist_matrix_df.loc[station].drop(station).nsmallest(k).index
        for neighbor in neighbors:
            edges.append((station, neighbor))
    return edges
```

For **Variant B (correlation-kNN):** Same function but applied to (1 − mean_abs_corr_matrix) as the "distance" (so highest correlation = smallest pseudo-distance = selected as neighbor).

**Internal Logic — Edge weight computation:**

For each directed edge (A → B):

```
edge_weight(distance_km, mean_abs_corr):
    distance_decay = exp(-distance_km / scale_km)      # scale_km = 200.0
    return distance_decay * mean_abs_corr
```

This formula gives high weight when A and B are both close **and** highly correlated. If one factor is weak, the weight is pulled down. The scale_km = 200.0 means a station 200 km away has its proximity weight reduced to exp(−1) ≈ 0.37; at 400 km it is 0.135; at 600 km it is 0.050 (essentially zero).

The exponential decay is preferred over 1/distance because: (a) it is bounded (never blows up for small d), (b) the characteristic scale is directly tunable, (c) it decays smoothly rather than having a heavy tail.

For **Variant B**, the distance_km in the edge_weight formula still uses actual geographic distance — the kNN selection uses correlation but the weight formula uses both.

**Internal Logic — Directed to undirected conversion:**

GNN message passing is symmetric. For each directed edge (A → B) in the kNN edge list, also add the reverse edge (B → A) with the same weight. This ensures every node can receive messages from all kNN neighbors. The resulting edge_index has up to 2 × N × k = 2 × 13 × 3 = 78 directed edge slots (fewer if graph is small enough that k exceeds available neighbors).

**Internal Logic — PyTorch Geometric Data object:**

```
station_to_idx = {name: i for i, name in enumerate(node_features_df.index)}

src = [station_to_idx[a] for (a, b) in all_directed_edges]
dst = [station_to_idx[b] for (a, b) in all_directed_edges]
weights = [computed_edge_weight for each edge]

edge_index = torch.tensor([src, dst], dtype=torch.long)      # shape (2, E)
edge_attr = torch.tensor(weights, dtype=torch.float32)        # shape (E,)

data = Data(x=X_tensor, edge_index=edge_index, edge_attr=edge_attr)
```

Also store `data.station_names = list(node_features_df.index)` as a list attribute for downstream labeling.

**Human-readable edge list CSV:** columns = [source_station, target_station, distance_km, mean_abs_corr, edge_weight, best_lag_steps, best_lag_strength].

**Validation:**
- Assert `edge_index.shape[0] == 2`.
- Assert all src and dst values in [0, 12].
- Assert `edge_attr` has same length as `edge_index.shape[1]`.
- Assert all edge weights > 0.
- Assert no self-loops (src[i] ≠ dst[i] for all i).
- Assert graph is connected (every node appears in at least one edge as src or dst).

---

### 6.5 `gnn/models.py`

**Purpose:** Define pure-PyTorch (no torch_geometric dependency required for forward pass math) implementations of GraphSAGE and GAT adapted for station-level graph with edge weights.

**Note on torch_geometric dependency:** The `Data` object from torch_geometric is used for graph storage and loading, but the actual forward pass of the models is implemented in pure PyTorch using dense adjacency matrices (feasible because N=13 is tiny). This mirrors the design philosophy of the parent project (avoids torch_geometric runtime requirements).

**GraphSAGEStationModel architecture:**

```
Input: X (13, in_features=12) and adjacency matrix A (13, 13) with edge weights.

Layer 1 — GraphSAGE hidden:
  - For each node i: aggregate = weighted_mean({X[j] for j ∈ N(i)})
    where weight = A[i,j] / sum(A[i,:])   (row-normalize by absolute weight sum)
  - concat = [X[i] || aggregate]           # shape (13, 2*in_features)
  - h1[i] = ReLU(W1 @ concat[i] + b1)    # shape (13, hidden_dim=32)

Layer 2 — GraphSAGE embedding:
  - For each node i: aggregate = weighted_mean({h1[j] for j ∈ N(i)})
  - concat = [h1[i] || aggregate]          # shape (13, 2*hidden_dim)
  - z[i] = W2 @ concat[i] + b2            # shape (13, embedding_dim=16)
  (No activation after last layer — embeddings are raw)

Decoder (for training only, detached at inference):
  - x_hat = W_dec @ z[i] + b_dec          # shape (13, 12)
  (Linear reconstruction of scaled input features)
```

Parameters: W1 ∈ ℝ^(hidden_dim × 2*in_features), W2 ∈ ℝ^(embedding_dim × 2*hidden_dim), W_dec ∈ ℝ^(in_features × embedding_dim).

**GATStationModel architecture:**

```
Input: X (13, in_features=12) and adjacency matrix A (13, 13).

Layer 1 — GAT hidden (num_heads=4):
  - Linear projection: H = X @ W_proj     # shape (13, head_dim*num_heads)
  - For each head h, each edge (i,j):
    e_ij^h = LeakyReLU(a_h^T @ [H_h[i] || H_h[j]])
    - Add signed edge bias: e_ij^h += sign(A[i,j]) * log1p(|A[i,j]|)
  - Attention mask: only edges (i,j) where A[i,j] ≠ 0 (kNN neighbors + self)
  - alpha_ij^h = softmax over j∈N(i) of e_ij^h
  - h1_h[i] = ELU( sum_j alpha_ij^h * H_h[j] )    # shape (13, head_dim)
  - h1[i] = concat(h1_h[i] for h in heads)         # shape (13, head_dim*num_heads)

Layer 2 — GAT embedding (single head):
  - Projection: h2 = h1 @ W2              # shape (13, embedding_dim=16)
  (No activation)

Decoder: same linear decoder as GraphSAGE.
```

**Shared training objective (reconstruction loss):**

```
loss = MSE(decoder(GNN(X, A)), X_scaled)
```

Both models are autoencoders: the GNN embeds X into z, and a linear decoder tries to reconstruct X from z. The loss drives the GNN to learn embeddings that preserve the information in node features, guided by the graph structure.

**Key hyperparameters (default values):**

| Parameter | Default | Notes |
|-----------|---------|-------|
| in_features | 12 | fixed by node_features.csv |
| hidden_dim | 32 | larger than parent project's 16, because here N=13 nodes total |
| embedding_dim | 16 | 2× parent project due to more meaningful task |
| num_heads (GAT only) | 4 | 13 nodes allows up to 4 heads without trivial attention |
| dropout | 0.1 | light dropout, N=13 is too small for heavy regularization |
| epochs | 300 | more than parent project's 200 |
| learning_rate | 0.001 | lower than parent's 0.01 to improve GAT stability |
| weight_decay | 0.001 | |
| gradient_clip_norm | 1.0 | applied every step to prevent GAT instability |

**Adjacency matrix construction from Data object:**

```
def data_to_adj(data, n_nodes=13):
    A = torch.zeros(n_nodes, n_nodes)
    src, dst = data.edge_index
    A[src, dst] = data.edge_attr
    return A   # shape (13, 13)
```

This dense adjacency matrix is passed into both models' forward methods. At N=13, a (13,13) dense tensor is 676 float32 values = negligible memory.

---

### 6.6 `gnn/trainer.py`

**Purpose:** Orchestrate GNN training for all 4 combinations (2 models × 2 graph variants), save checkpoints, embeddings, and loss curves.

**Inputs:**
- `outputs/station_graph_distance_knn.pt` and `outputs/station_graph_corr_knn.pt`
- Hyperparameter dict from `config_spatial.yaml`

**Outputs per run (4 runs total):**
- `outputs/checkpoints/<model>_<variant>_best.pt` — model state dict at best loss
- `outputs/embeddings/<model>_<variant>_embeddings.csv` — 13 rows × embedding_dim columns, index = station names
- `outputs/loss_curves/<model>_<variant>_loss.csv` — epoch, train_loss
- `outputs/reports/gnn_training_report.json`

**Training loop per run:**

```
1. Load Data object, convert to dense adjacency matrix A (13×13).
2. Extract X = data.x (13×12 tensor, already standardized).
3. Instantiate model (GraphSAGEStationModel or GATStationModel).
4. Instantiate Adam optimizer with lr and weight_decay.
5. For each epoch:
   a. Forward pass: z = model.encode(X, A)   → (13, embedding_dim)
   b. Reconstruction: x_hat = model.decode(z) → (13, 12)
   c. Loss: MSE(x_hat, X)
   d. Backprop.
   e. Gradient clip: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
   f. Optimizer step.
   g. If loss < best_loss: save checkpoint, save current z as best_embeddings.
   h. If loss is NaN or Inf: log CRITICAL, mark run as failed, break.
   i. Log epoch, loss every 50 epochs.
6. After training:
   a. Check embedding variance collapse: if std(best_embeddings) < 1e-4, mark COLLAPSED.
   b. Save best_embeddings as CSV (rows = stations, columns = dim_0..dim_{embedding_dim-1}).
   c. Save loss curve CSV.
   d. Append to gnn_training_report.json.
```

**Embedding CSV format:**

```
station,dim_0,dim_1,...,dim_15
BRAGE,0.234,−0.187,...
GJOAFELTET,...
```

**Validation checks after training:**
- Final loss should be finite.
- Embedding std across all 13×embedding_dim values should be > 0.01.
- Pairwise Euclidean distances between embeddings should not all be < 0.001 (collapse).
- PCA on embeddings: first 2 PCs should explain > 30% of variance combined (if < 30%, embeddings are likely random noise due to failed training).

---

### 6.7 `gnn/embeddings.py`

**Purpose:** Project saved embeddings into 2D using PCA, t-SNE, UMAP. Compute embedding quality metrics.

**Inputs:** All `outputs/embeddings/*.csv` files.

**Outputs per embedding file:**
- `outputs/projections/<model>_<variant>_pca_2d.csv` — 13 rows, columns: station, x, y
- `outputs/projections/<model>_<variant>_tsne_2d.csv`
- `outputs/projections/<model>_<variant>_umap_2d.csv` (if umap-learn installed)
- `outputs/analysis/embedding_metrics.csv` — quality metrics per run

**t-SNE parameters:** With only 13 points, use `perplexity=4` (rule of thumb: perplexity << N; for N=13 use perplexity = min(4, N//3)). `n_iter=1000`, `random_state=42`.

**UMAP parameters:** `n_neighbors=4`, `min_dist=0.1`, `random_state=42`. If N < 5 neighbors, reduce n_neighbors to N-1.

**Embedding metrics computed:**
- `mean_pairwise_dist`: average Euclidean distance between all 13×12/2 = 78 station pairs.
- `std_pairwise_dist`: std of pairwise distances.
- `avg_embedding_variance`: mean of per-dimension variance across all 13 stations.
- `sparsity`: fraction of embedding values with |v| < 1e-3.

---

### 6.8 `analysis/clustering.py`

**Purpose:** Cluster the 13 stations in embedding space. Compare to geographic and climate-similarity clusters.

**Inputs:**
- `outputs/embeddings/*.csv` (trained embeddings)
- `data/processed/node_features.csv` (raw summary stats for direct clustering comparison)
- `data/raw/stations_coords.csv` (geographic coordinates)

**Outputs:**
- `outputs/analysis/cluster_assignments.csv` — one column per run (model+variant+k), rows = stations
- `outputs/analysis/clustering_summary.json`

**Methods:**
- KMeans with k = 2, 3, 4. Random state = 42. n_init = 10.
- Agglomerative hierarchical clustering (Ward linkage) with k = 2, 3, 4.
- Direct clustering on scaled `node_features.csv` for baseline comparison.
- Geographic clustering using lat/lon with same k values for geographic baseline.

**Comparison metrics:**
- Adjusted Rand Index (ARI) between embedding-based and feature-based cluster assignments.
- Adjusted Rand Index between embedding-based and geographic cluster assignments.
- Silhouette score for each k.

**Interpretation guidance:** If ARI(embedding, feature-based) is high but ARI(embedding, geographic) is low → GNN learned climate similarity, ignoring geography. If the opposite → GNN learned geographic proximity. Both are valid findings worth reporting.

---

### 6.9 `analysis/lag_analysis.py`

**Purpose:** Identify station pairs with statistically significant lagged correlations and validate them against prevailing wind direction (bearing sanity check).

**Inputs:**
- `data/processed/best_lag.csv`
- `data/processed/best_lag_strength.csv`
- `data/raw/stations_coords.csv`
- Per-station wind_from_direction series (loaded from cleaned CSVs) for computing mean wind direction during the lag windows.

**Outputs:**
- `outputs/analysis/lag_bearing_check.csv` — columns: source_station, target_station, best_lag_steps, lag_strength, bearing_deg, mean_wind_dir, bearing_wind_agreement (bool), physically_credible (bool)

**Logic:**
1. For each ordered pair (A, B): read best_lag and best_lag_strength.
2. If |best_lag_strength| < 0.3: mark as "not significant", include in CSV but flag accordingly.
3. Compute bearing from A to B using the formula in Section 6.3.
4. For positive lag (A leads B): the wind should be blowing from A toward B during the lag window. Load `wind_from_direction` for station A during the period. Compute circular mean of that direction during the lag window (using alignment-period timestamps). If circular_mean is within ±45° of bearing_A_to_B: set `physically_credible = True`.
5. For negative lag (B leads A): swap the comparison — wind from B toward A.

---

### 6.10 `visualization/map_plot.py`

**Purpose:** Render the station graph on a real geographic map with polylines for edges and circles for nodes. Primary sanity check and reporting artifact.

**Inputs:**
- `data/raw/stations_coords.csv`
- `outputs/edge_list_distance_knn.csv` and `outputs/edge_list_corr_knn.csv`

**Outputs:**
- `outputs/visualizations/station_map_distance_knn.html` (interactive Folium map)
- `outputs/visualizations/station_map_corr_knn.html`
- `outputs/visualizations/station_map_distance_knn.png` (static, via matplotlib + Cartopy; fallback to offline static export)

**Map parameters:**
- Center: `[coords_df.latitude.mean(), coords_df.longitude.mean()]` — approximately (62.0°N, 3.5°E).
- `zoom_start=5` (covers the full North Sea + Norwegian Sea at a glance).
- Station markers: `folium.CircleMarker`, radius=8, popup = station name + lat/lon, fill=True, color="#2B6CB0" (blue).
- Edges: `folium.PolyLine`, weight proportional to edge_weight (scaled to 2–8 pixels), opacity=0.7, color="#E53E3E" (red).
- Tooltip on edge: shows source, target, distance_km, mean_abs_corr, edge_weight.

**Folium bug note:** Use `folium.PolyLine(...)` not `m.PolyLine(...)` (the PDF explicitly flags this).

**Static PNG export:** If cartopy is installed, use `PlateCarree` projection with coastlines. If not installed, use a simple matplotlib scatter on (lon, lat) axes with manual line drawing — this is a fallback that looks less professional but always works.

---

### 6.11 `visualization/heatmaps.py`

**Purpose:** Visualize the 13×13 matrices as annotated heatmaps for quick interpretation.

**Inputs:** All CSVs in `data/processed/`.

**Outputs (all PNG):**
- `outputs/visualizations/heatmap_distance_matrix.png`
- `outputs/visualizations/heatmap_correlation_air_temperature.png`
- `outputs/visualizations/heatmap_correlation_relative_humidity.png`
- `outputs/visualizations/heatmap_correlation_wind_speed.png`
- `outputs/visualizations/heatmap_correlation_dew_point_temperature.png`
- `outputs/visualizations/heatmap_correlation_wind_from_direction.png`
- `outputs/visualizations/heatmap_best_lag.png`
- `outputs/visualizations/heatmap_best_lag_strength.png`
- `outputs/visualizations/heatmap_node_features.png` (standardized, 13×12)
- `outputs/visualizations/heatmap_edge_weights_distance_knn.png`
- `outputs/visualizations/heatmap_edge_weights_corr_knn.png`

**Seaborn parameters:**
- Distance matrix: `cmap="YlOrRd"`, `annot=True`, `fmt=".0f"`, `vmin=0`.
- Correlation matrices: `cmap="RdBu_r"`, `annot=True`, `fmt=".2f"`, `vmin=-1`, `vmax=1`.
- Best lag: `cmap="coolwarm"`, `annot=True`, `fmt=".0f"`, `center=0`.
- Node features: `cmap="viridis"`, standardize values before plotting.

---

### 6.12 `reports/generator.py`

**Purpose:** Aggregate all computed artifacts into a human-readable Markdown report and a machine-readable JSON summary.

**Inputs:** All CSV and JSON files in `data/processed/`, `outputs/embeddings/`, `outputs/analysis/`.

**Outputs:**
- `outputs/reports/spatial_summary.md`
- `outputs/reports/spatial_summary.json`

**Report sections:**
1. Metadata: run timestamp, random seed, Python version, torch version, config hash.
2. Station inventory: 13 stations, coordinate validity, raw row counts.
3. Node feature matrix: describe shape, mean/std per column, NaN count.
4. Distance matrix: min/max/mean distance, nearest and farthest pairs.
5. Correlation results: top-5 most correlated station pairs per feature. Top-5 strongest lagged pairs. Count of physically credible lags.
6. Graph construction: edge count, density, isolated nodes per variant.
7. GNN training: final loss, embedding collapse status, embedding quality metrics per run.
8. Clustering: silhouette scores, ARI against feature-based and geographic baselines, qualitative interpretation (geography-dominated vs. climate-dominated).
9. Key findings: narrative paragraph summarizing what the model learned about cross-station relationships.
10. Links to output artifacts: relative paths to all PNGs and HTMLs.

---

## 7. File and Folder Structure

```
workspace_root/
│
├── data_individual_gnn-main/        ← EXISTING, DO NOT MODIFY
│   └── data_individual_gnn-main/
│       ├── data/                    ← shared raw CSVs (read-only from spatial_analysis)
│       └── results/                 ← per-station outputs
│
└── spatial_analysis/                ← NEW FOLDER (everything here is new)
    │
    ├── main_spatial.py              ← orchestrator for full pipeline
    ├── config_spatial.yaml          ← all tunable parameters
    ├── requirements_spatial.txt     ← additional dependencies
    │
    ├── data/
    │   ├── raw/
    │   │   └── stations_coords.csv  ← MUST CREATE MANUALLY (Section 8)
    │   └── processed/               ← generated by preprocessing modules
    │       ├── node_features.csv
    │       ├── node_feature_scaler.json
    │       ├── distance_matrix.csv
    │       ├── correlation_air_temperature.csv
    │       ├── correlation_relative_humidity.csv
    │       ├── correlation_wind_speed.csv
    │       ├── correlation_dew_point_temperature.csv
    │       ├── correlation_wind_from_direction.csv
    │       ├── best_lag.csv
    │       └── best_lag_strength.csv
    │
    ├── preprocessing/
    │   ├── __init__.py
    │   ├── features.py
    │   ├── distance.py
    │   └── correlation.py
    │
    ├── graph/
    │   ├── __init__.py
    │   └── spatial_graph.py
    │
    ├── gnn/
    │   ├── __init__.py
    │   ├── models.py
    │   ├── trainer.py
    │   └── embeddings.py
    │
    ├── analysis/
    │   ├── __init__.py
    │   ├── clustering.py
    │   ├── lag_analysis.py
    │   └── comparison.py
    │
    ├── visualization/
    │   ├── __init__.py
    │   ├── map_plot.py
    │   ├── embedding_plot.py
    │   └── heatmaps.py
    │
    ├── reports/
    │   ├── __init__.py
    │   └── generator.py
    │
    ├── outputs/                     ← generated by pipeline runs
    │   ├── station_graph_distance_knn.pt
    │   ├── station_graph_corr_knn.pt
    │   ├── edge_list_distance_knn.csv
    │   ├── edge_list_corr_knn.csv
    │   ├── checkpoints/
    │   ├── embeddings/
    │   ├── loss_curves/
    │   ├── projections/
    │   ├── analysis/
    │   ├── visualizations/
    │   └── reports/
    │
    └── tests/
        ├── test_features.py
        ├── test_distance.py
        ├── test_correlation.py
        ├── test_graph.py
        ├── test_models.py
        ├── test_trainer.py
        └── test_end_to_end.py
```

---

## 8. Station Coordinates Reference File

This file must be created at `spatial_analysis/data/raw/stations_coords.csv` before running the pipeline. The coordinates are verified geographic positions of the Norwegian Continental Shelf (NCS) offshore platforms. All positions in WGS84 decimal degrees.

```csv
station,latitude,longitude,sea_area,platform_type
BRAGE,60.5363,3.0455,North Sea,Fixed jacket
GJOAFELTET,61.3333,2.8667,North Sea / Norwegian Sea border,Semi-submersible
GRANEFELTET,59.1667,2.4167,North Sea,Fixed jacket
HEIDRUN,65.3167,7.3167,Norwegian Sea,TLP (tension-leg)
KVITEBJORNFELTET,61.0333,2.5667,North Sea,Semi-submersible
NORNE,66.0167,8.0833,Norwegian Sea,FPSO
OSEBERG_C,60.5167,2.8333,North Sea,Fixed jacket
OSEBERG_SOR,60.3667,2.7667,North Sea,Fixed jacket
SLEIPNER_A,58.3667,1.9167,North Sea,Concrete gravity
SNORRE_B,61.5000,2.2167,North Sea / Norwegian Sea border,Semi-submersible
STATFJORD_A,61.2500,1.8500,North Sea,Concrete gravity
TROLL_A,60.6500,3.7167,North Sea,Concrete gravity
VISUNDFELTET,61.4333,2.4333,Norwegian Sea,Semi-submersible
```

**Coordinate Notes:**

The coordinates above are approximate centroid positions of the respective license blocks / platform locations based on publicly available Norwegian Petroleum Directorate (NPD) data and published field development reports. Key geographic facts:
- NORNE is the northernmost station at 66°N — most isolated geographically, highest risk of being disconnected in a hard distance threshold graph (this is why kNN is chosen over threshold-based edge selection).
- HEIDRUN at 65.3°N is the second-northernmost.
- SLEIPNER_A at 58.4°N is the southernmost.
- The north–south span is approximately 850 km.
- The east–west span is approximately 430 km.
- At 60°N, `cos(60°) = 0.5`, meaning 1° longitude = ~55.6 km. Haversine corrects this.

**Verification step required before running:** Before executing the pipeline, cross-check all 13 coordinates against the NPD FactPages (https://factpages.npd.no). If a coordinate differs from the NPD value by more than 0.1°, update the CSV and log the discrepancy in `data/raw/COORDINATE_VERIFICATION_LOG.md`.

---

## 9. Detailed Function-Level Responsibilities

### 9.1 `main_spatial.py` — Orchestrator

**Functions:**

`parse_args()`:
- Arguments: `--config` (default: `config_spatial.yaml`), `--data_dir` (path to raw station CSVs), `--results_dir` (parent project results dir for cleaned CSVs), `--seed` (default: 42), `--skip_gnn` (flag to run preprocessing only), `--log_level`.

`load_config(path)`:
- Read YAML. Validate required keys present. Return a flat dict.

`setup_logging(level, output_dir)`:
- Create `outputs/spatial_pipeline.log` with FileHandler. Console StreamHandler. Format: `%(asctime)s %(levelname)s %(module)s %(message)s`.

`set_seed(seed)`:
- `random.seed(seed)`, `np.random.seed(seed)`, `torch.manual_seed(seed)`.

`find_latest_cleaned_dir(results_root)`:
- Scan `results_root` for subdirectories matching pattern `run_YYYYMMDD_HHMMSS`. Return the most recent (lexicographic sort on the timestamp string is correct). If none found, return None and log a warning that raw CSVs will be used instead.

`run_pipeline(config, args)`:
- Call each stage in order, wrapped in try/except. If a stage fails, log the error with full traceback and exit with code 1 unless `strict_mode=False`, in which case attempt to continue from the next independent stage.
- Stage interdependencies:
  - features.py, distance.py, correlation.py: all independent → can run in parallel
  - spatial_graph.py: depends on features.py, distance.py, correlation.py
  - trainer.py: depends on spatial_graph.py
  - embeddings.py: depends on trainer.py
  - clustering.py, lag_analysis.py, comparison.py: depend on embeddings.py
  - map_plot.py, heatmaps.py: depend on correlation.py, spatial_graph.py
  - embedding_plot.py: depends on embeddings.py
  - generator.py: depends on all of the above

`save_run_metadata(config, args, output_dir)`:
- Write `outputs/run_metadata.json` with: timestamp, git commit hash (if available), config dict, Python version, torch version, numpy version, CUDA availability, platform, hostname.

---

### 9.2 `config_spatial.yaml` — Configuration Schema

```yaml
# Data paths
data_dir: "../data_individual_gnn-main/data_individual_gnn-main/data"
results_dir: "../data_individual_gnn-main/data_individual_gnn-main/results"
coords_file: "data/raw/stations_coords.csv"
output_dir: "outputs"

# Reproducibility
random_seed: 42

# Node feature settings
linear_features:
  - air_temperature
  - relative_humidity
  - wind_speed
  - dew_point_temperature
circular_features:
  - wind_from_direction
include_wind_speed_quantiles: true   # adds p10, p90 as features 11-12

# Correlation settings
max_lag_steps: 6
correlation_method: "pearson"        # or "spearman" for robustness check
min_shared_rows_for_correlation: 50  # warn if fewer shared timestamps
lag_significance_threshold: 0.3     # |r| threshold for "significant" lag
wind_bearing_tolerance_deg: 45       # ±deg for physically credible lag check

# Graph construction
k_neighbors: 3
scale_km: 200.0                      # exponential decay scale

# GNN training
hidden_dim: 32
embedding_dim: 16
gnn_epochs: 300
gnn_lr: 0.001
weight_decay: 0.001
gradient_clip_norm: 1.0
dropout: 0.1
gat_num_heads: 4
train_graphsage: true
train_gat: true

# Analysis
cluster_k_values: [2, 3, 4]

# Runtime
strict_mode: false
log_level: "INFO"
```

---

## 10. Training / Processing / Execution Pipeline

### Detailed Step-by-Step

**Step 1: Load station DataFrames**

For each of the 13 stations:
1. Check if `<results_dir>/<latest_run>/<STATION>/cleaned/cleaned.csv` exists.
2. If yes: load it. It already has the 5 feature columns plus a timestamp index.
3. If no: use DataDiscoveryEngine from parent project to discover and merge raw CSVs, then run DataCleaner. This re-runs the cleaning logic from the parent project within the spatial pipeline, using the same `missing_impute_strategy`, `outlier_method`, and `outlier_treatment` settings read from the parent project's `config.yaml`.
4. Store all 13 DataFrames in `station_dfs: Dict[str, pd.DataFrame]`.

**Step 2: Build node features (features.py)**

1. Confirm 5 feature columns present in each DataFrame.
2. Compute 12 statistics per station (see 6.1 details).
3. Assemble (13, 12) DataFrame.
4. Standardize with StandardScaler; save scaler params.
5. Save raw (unstandardized) to `node_features.csv` for human inspection.
6. The standardized version is produced at Step 6 (graph construction stage).

**Step 3: Build distance matrix (distance.py)**

1. Load `stations_coords.csv`.
2. Compute haversine for all 13×13 pairs.
3. Enforce diagonal = 0 and symmetry.
4. Save.

**Step 4: Align time series (correlation.py, internal)**

For each feature:
1. Extract that feature's column from all 13 station DataFrames.
2. Set station name as column name.
3. Concatenate into a wide DataFrame: index = timestamps, columns = station names.
4. Drop rows with any NaN (inner join).
5. Log the number of aligned rows. If < 50, issue WARNING.

This aligned DataFrame is the shared time reference for all cross-station computations.

**Step 5: Zero-lag correlation (correlation.py)**

For each of the 5 features:
1. Apply Pearson `.corr()` to the aligned wide DataFrame.
2. Assert shape (13, 13).
3. Save.

**Step 6: Lagged correlation (correlation.py)**

For each ordered pair (A, B) (169 pairs including diagonal), for each of the 5 features:
1. Compute lag correlation for lags −6 to +6.
2. Find the best lag and its correlation value.
3. Store in 13×13 matrices (one per feature).

Average best lags across features (use wind_speed and air_temperature as primary indicators). Save mean best_lag and mean best_lag_strength matrices.

**Step 7: Graph construction (spatial_graph.py)**

1. Load node_features.csv, standardize, convert to tensor X (13, 12).
2. Load distance_matrix.csv.
3. Load all 5 correlation matrices, compute mean_abs_corr (13, 13).
4. Build Variant A kNN edges using distance.
5. Build Variant B kNN edges using correlation.
6. Compute edge weights for both variants.
7. Add reverse edges.
8. Build PyG Data objects.
9. Save .pt files and edge list CSVs.

**Step 8: GNN Training — GraphSAGE Variant A (distance_kNN)**

1. Load `station_graph_distance_knn.pt`.
2. Convert to dense adjacency A (13, 13).
3. Instantiate `GraphSAGEStationModel(in_features=12, hidden_dim=32, embedding_dim=16)`.
4. Train 300 epochs with Adam (lr=0.001, weight_decay=0.001).
5. Gradient clip 1.0 every step.
6. Save best checkpoint and embeddings.

**Step 9–11: Repeat for remaining 3 model/variant combinations.**

(GraphSAGE Variant B, GAT Variant A, GAT Variant B)

**Step 12: Embedding analysis (embeddings.py)**

For each of 4 embedding CSVs: PCA, t-SNE, UMAP projections, quality metrics.

**Step 13: Clustering (clustering.py)**

KMeans and hierarchical on all embedding variants and on raw node_features. Compute ARI cross-comparisons.

**Step 14: Lag analysis (lag_analysis.py)**

Bearing computation and wind direction sanity check for all significant station pairs.

**Step 15: Visualizations**

Map plots, heatmaps, embedding scatter plots.

**Step 16: Reports**

Aggregate all outputs into Markdown and JSON.

---

## 11. Evaluation and Validation Pipeline

### 11.1 Data Validation Checkpoints

| Stage | Check | Expected Value | Action on Failure |
|-------|-------|---------------|-------------------|
| features.py | shape of node_features.csv | (13, 12) | raise ValueError |
| features.py | NaN count | 0 | fill with 0, log WARN |
| features.py | circ_mean range | [0, 360) | raise ValueError |
| distance.py | diagonal | all 0 | raise ValueError |
| distance.py | symmetry | max diff < 1e-6 | log WARN, symmetrize |
| distance.py | max distance | < 2000 km | log WARN |
| correlation.py | diagonal of corr matrices | 1.0 ± 1e-6 | raise ValueError |
| correlation.py | value range | [−1, 1] | clip and log WARN |
| correlation.py | shared rows count | ≥ 50 | log WARN |
| spatial_graph.py | self-loops | zero | raise ValueError |
| spatial_graph.py | isolated nodes | zero | log WARN |
| spatial_graph.py | negative weights | none | raise ValueError |
| trainer.py | final loss | finite | mark run FAILED |
| trainer.py | embedding collapse | std > 0.01 | mark run COLLAPSED |
| trainer.py | embedding pairwise dist | not all < 0.001 | mark run COLLAPSED |

### 11.2 GNN Output Validation

After training all 4 runs, compute:
- Reconstruction loss on training set (in-sample — this is unsupervised so there is no test set).
- Evaluate that embeddings have meaningful structure: run KMeans with k=2 on embeddings and compute silhouette score. A silhouette score > 0.2 suggests the embeddings encode real structure. Below 0.1 indicates embedding failure.
- Compare embedding distance between the 5 geographically closest pairs vs. the 5 farthest pairs. If GNN used the distance-kNN graph correctly, embeddings of close stations should be closer to each other (lower mean pairwise embedding distance) than embeddings of far stations. If not, log a "weak spatial encoding" warning.

### 11.3 Correlation Sanity Checks

- SLEIPNER_A (southernmost, North Sea) should have low correlation with NORNE (northernmost, Norwegian Sea) for most features, because they are separated by ~850 km and experience different weather systems. If |r_wind_speed(SLEIPNER_A, NORNE)| > 0.7, log a WARNING and manually inspect aligned timestamps (possible data contamination).
- Stations in the same geographic cluster (e.g., BRAGE + OSEBERG_C + OSEBERG_SOR + TROLL_A — all in North Sea, separated by < 200 km) should have |r_air_temperature| > 0.5 in zero-lag correlation. If not, check time alignment.

---

## 12. Configuration Management Strategy

All tunable parameters live exclusively in `config_spatial.yaml`. No hardcoded numeric constants anywhere in the code. Every module that uses a parameter must receive it through the config dict or as an explicit function argument (not via global variables).

Version the config file with the code. Each run saves a copy of the active config inside `outputs/run_metadata.json`.

Command-line arguments can override any config key at runtime, mirroring the parent project's design. The merge order is: config_spatial.yaml defaults → CLI overrides.

Environment-specific paths (data_dir, results_dir) should also be settable via environment variables `SPATIAL_DATA_DIR` and `SPATIAL_RESULTS_DIR`, checked before config file values.

---

## 13. Logging and Monitoring Strategy

**Log levels used:**

- `DEBUG`: per-station computation details (row counts, individual correlation values).
- `INFO`: stage start/end, stage duration, key output shapes.
- `WARNING`: data quality issues (low shared rows, near-zero std, missing stations).
- `ERROR`: stage-level failures that don't stop the pipeline (in non-strict mode).
- `CRITICAL`: failures that stop the pipeline (NaN loss, missing coordinate file).

**Log files:**
- `outputs/spatial_pipeline.log` — full log for the current run.
- `outputs/spatial_errors.log` — errors and criticals only.

**Progress tracking:** Each stage logs start time, end time, and elapsed seconds at INFO level. Useful for profiling on large datasets.

**Loss monitoring:** The training loop logs `epoch, loss` to console every 50 epochs AND appends to a rolling buffer. If loss increases for 50 consecutive epochs after the first 100, log a WARNING "possible training instability".

---

## 14. Error Handling Strategy

### 14.1 Error Categories

**Class A — Stop-pipeline errors (always halt):**
- `stations_coords.csv` not found.
- Node feature matrix NaN rate > 50%.
- No edges in constructed graph (all stations isolated).
- Torch not installed.

**Class B — Stage-fail errors (halt in strict_mode, skip in non-strict):**
- A station's cleaned data not found and raw CSVs also absent.
- Fewer than 3 stations have sufficient aligned time series for correlation.
- GNN training produces NaN loss on all 4 runs.

**Class C — Data quality warnings (continue, flag in report):**
- Individual station missing features.
- Fewer than 50 shared rows for a specific pair's correlation.
- Single GNN run collapses.
- Lag physically inconsistent with wind direction.

### 14.2 Exception Hierarchy

Define a module-level exception class hierarchy in `spatial_analysis/exceptions.py`:
```
SpatialPipelineError (base)
  ├── StationNotFoundError
  ├── CoordinateFileNotFoundError
  ├── InsufficientAlignedDataError
  ├── GraphConstructionError
  │   └── IsolatedNodeError
  └── GNNTrainingFailureError
      └── EmbeddingCollapseError
```

### 14.3 Recovery Strategies

- **Missing station:** Fill row in node_features.csv with zeros; set a "quality_flag" column in node_features.csv to "MISSING". Do not build edges for that station in graph construction. Log CRITICAL if more than 2 stations are missing.
- **Collapsed embeddings:** Save the collapsed embeddings with a `_COLLAPSED` suffix so the file is distinguishable. Do not use them in downstream clustering. The map plot and reports should clearly label collapsed runs.
- **Graph with isolated node:** If after kNN edge selection a node has zero edges (only possible if N < k, which cannot happen for N=13 and k=3), increase k to N-1 for that node only and log a WARNING.

---

## 15. Testing Strategy

### 15.1 Unit Tests

**`test_features.py`:**
- Test `circular_mean_deg` on known inputs: `[350, 10]` should return approximately `0.0°` not `180°`.
- Test `circular_std_deg` on uniform direction distribution: should return the maximum circular std.
- Test `build_node_features` with mock DataFrames for 3 stations: assert shape (3, 12), assert no NaN.
- Test `build_node_features` with one station having all-NaN wind_from_direction: assert fills with 0 and logs warning.

**`test_distance.py`:**
- Test `haversine` on known pairs: London (51.5°N, 0°W) to Paris (48.9°N, 2.3°E) ≈ 340 km. Assert result within 5 km.
- Test `build_distance_matrix` returns symmetric matrix with zero diagonal.
- Test with identical coordinates: returns 0.

**`test_correlation.py`:**
- Test `align_stations` with 3 mock station DataFrames with partial timestamp overlap: assert inner join returns only shared rows.
- Test `pairwise_correlation` on perfectly correlated mock series: diagonal = 1.0, off-diagonal = 1.0.
- Test `lagged_correlation` with a series A and B = A.shift(3): best lag should be +3.
- Test `bearing_deg` with stations directly north: should return 0°. Directly east: 90°.

**`test_graph.py`:**
- Test `build_knn_graph` with mock 5×5 distance matrix: each row has exactly k selected neighbors.
- Test `edge_weight` formula at d=0: weight = 0 * |r| = 0 (special case: if d=0, weight = |r|, handle division edge case).
- Test Data object construction: assert edge_index.shape[0] == 2, assert edge_attr.shape[0] == edge_index.shape[1].
- Test no self-loops in output.

**`test_models.py`:**
- Test GraphSAGEStationModel forward pass with N=5 mock nodes, in_features=4: assert output embedding shape (5, embedding_dim).
- Test GATStationModel with mock adjacency: assert no NaN in output.
- Test decoder output shape matches input shape.
- Test gradient flows through both models (torch.autograd.grad not None for all parameters).

**`test_trainer.py`:**
- Test one training step with mock Data object: assert loss decreases over 10 epochs for GraphSAGE.
- Test NaN detection: inject NaN into graph data and assert run is marked FAILED.
- Test checkpoint saving: assert checkpoint file exists after training.

### 15.2 Integration Test

**`test_end_to_end.py`:**
- Use 3 mock stations with synthetic time series and coordinates.
- Run full pipeline from `main_spatial.py`.
- Assert all expected output files exist.
- Assert `spatial_summary.json` is valid JSON.
- Assert node_features.csv has correct shape.
- Assert embedding files have 3 rows (one per mock station).

### 15.3 Test Coverage Target

Aim for > 80% line coverage on `preprocessing/`, `graph/`, and `gnn/` modules. Lower priority for `visualization/` and `reports/` (harder to unit-test output quality).

---

## 16. Deployment Strategy

### 16.1 Local Execution (Primary Target)

```bash
cd spatial_analysis/
pip install -r requirements_spatial.txt
python main_spatial.py --config config_spatial.yaml
```

### 16.2 Additional Dependencies (beyond parent project)

The parent project already provides: numpy, pandas, scikit-learn, scipy, torch, matplotlib, seaborn, networkx, pyyaml, umap-learn. Additional requirements for spatial_analysis:

```
torch-geometric>=2.3.0   # for Data object storage and .pt serialization
folium>=0.14.0           # interactive map
cartopy>=0.21.0          # static map (optional, graceful fallback if absent)
pytest>=7.0.0            # testing
```

Note: `torch-geometric` is used only for `Data` object storage and `.pt` serialization (not for model forward passes). If torch-geometric installation fails (common on Windows), implement a pure-Python fallback `SpatialData` dataclass that mimics the `Data` interface and saves/loads via `pickle` instead.

### 16.3 Docker (optional)

The parent project provides a `Dockerfile`. Extend it by adding the 4 additional packages above.

### 16.4 Conda Environment Extension

The parent project provides `environment.yml`. Add to the `pip:` section:
```yaml
  - torch-geometric
  - folium
  - cartopy
  - pytest
```

---

## 17. Risk Assessment

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| Coordinate inaccuracy | Medium | Medium | Verify against NPD FactPages before run; log verification results |
| Insufficient aligned timestamps (< 50 shared rows for a pair) | Low | Medium | Warn but proceed; correlation estimate will be marked unreliable |
| GAT training instability (already observed in parent project) | High | Low | GraphSAGE is primary; GAT is comparison only; gradient clipping + lower LR applied |
| Embedding collapse (all stations embed to same vector) | Low | High | Detect via std threshold and pairwise distance; mark collapsed runs; report clearly |
| kNN graph leaving NORNE isolated | Low (kNN prevents it) | High | kNN by design guarantees each node has ≥ k edges |
| Correlation confounded by shared large-scale weather systems | Certain | Low | Expected behavior; lag analysis partially disentangles this; document in report |
| torch_geometric install failure on Windows | Medium | Medium | Pure-Python fallback SpatialData class |
| Raw CSV schema drift across stations | Low (parent project handles this) | Medium | Re-use parent project's DataCleaner for stations without cleaned CSVs |
| Loss function NaN due to numerical overflow | Low | High | Gradient clipping + lower LR; detect and mark FAILED; do not save bad embeddings |
| Circular mean of wind_from_direction collapses near 0°/360° boundary | Low | Low | arctan2-based formula handles this correctly by design |

---

## 18. Reproducibility Requirements

1. Random seed = 42 (default). All random operations use this seed: numpy, torch, sklearn.
2. Station ordering must be deterministic and alphabetical: BRAGE, GJOAFELTET, GRANEFELTET, HEIDRUN, KVITEBJORNFELTET, NORNE, OSEBERG_C, OSEBERG_SOR, SLEIPNER_A, SNORRE_B, STATFJORD_A, TROLL_A, VISUNDFELTET. The integer index in the graph (station_to_idx) is determined by this order.
3. `run_metadata.json` saves the exact config, seed, and library versions.
4. The inner join alignment timestamps must be sorted chronologically before the inner join to ensure a consistent shared index regardless of per-station file discovery order.
5. StandardScaler is fit on the full (13, 12) node feature matrix once. The scaler's mean_ and scale_ are saved to `node_feature_scaler.json`. Re-running must produce the same scaled values if input node_features.csv is unchanged.
6. All random weight initializations in PyTorch must use the set global seed. Set `torch.manual_seed(seed)` before instantiating each model.

---

## 19. Performance Considerations

### 19.1 Data Volume

Aligned time series: each station has ~700,000–886,000 rows. An inner join on timestamps across 13 stations on a single feature will reduce to the overlap between the series. For monthly CSV files from 2014 to ~2026, this is approximately 10 years × 8760 hourly rows × fraction_aligned. Even at 50% alignment efficiency, this is ~43,800 rows. Computing Pearson correlation on 43,800 × 13 is fast (< 1 second on any modern CPU).

The lagged correlation loop iterates over 13×13 = 169 pairs × 5 features × 13 lag values = 10,985 Pearson computations. Each computation on a 43,000-row series takes approximately 10ms. Total: ~110 seconds on a single core. This is acceptable. If speed is needed, parallelize the outer (pair) loop with `concurrent.futures.ThreadPoolExecutor`.

### 19.2 GNN Training

With N=13 nodes and (13, 12) input, a full forward-backward pass takes < 1 millisecond on CPU. 300 epochs × 4 runs = 1200 forward-backward passes. Total training time: < 1 second on any CPU. No GPU required.

### 19.3 Memory

The largest objects in memory simultaneously:
- 13 station DataFrames: ~13 × 80 MB = ~1 GB peak during correlation computation.
- After correlation is computed, DataFrames can be released. Memory drops to < 100 MB.
- Add a `station_dfs = None; gc.collect()` call after correlation.py completes to release the DataFrames.

### 19.4 Disk

All processed files are small (< 1 MB each). Total disk usage for one run: < 50 MB including all visualizations.

---

## 20. Security Considerations

This is a research pipeline running on local data. No network requests are made except by Folium (which loads map tiles from OpenStreetMap/CartoDB servers in the generated HTML at view time — not at generation time). No user inputs are processed. No authentication tokens are needed.

File path inputs from config or CLI should be sanitized to prevent directory traversal: use `pathlib.Path(user_input).resolve()` and assert the resolved path is within the expected workspace root.

Do not log raw CSV values at DEBUG level if the station data is considered proprietary.

---

## 21. Step-by-Step Implementation Roadmap

### Phase 0 — Environment Setup (Day 1)
1. Create `spatial_analysis/` folder structure as specified in Section 7.
2. Create `stations_coords.csv` using the values in Section 8. Verify against NPD FactPages.
3. Install additional dependencies.
4. Write `config_spatial.yaml` with all default values.
5. Write `spatial_analysis/exceptions.py` with the exception hierarchy.

### Phase 1 — Preprocessing Modules (Days 2–3)
6. Implement `preprocessing/features.py` and its tests.
7. Run tests. Verify node_features.csv shape = (13, 12) and visual inspection of values makes physical sense (e.g., NORNE has lower air_temperature_mean than SLEIPNER_A due to higher latitude).
8. Implement `preprocessing/distance.py` and its tests.
9. Run tests. Verify London–Paris test case. Inspect distance matrix heatmap: SLEIPNER_A–NORNE should be the longest distance (~850 km).
10. Implement `preprocessing/correlation.py` (alignment + zero-lag Pearson only, no lag yet) and tests.
11. Verify that `corr_wind_speed(BRAGE, OSEBERG_C)` > 0.5 (they are ~100 km apart in the North Sea).
12. Add lagged correlation to `correlation.py`. Test with synthetic shifted series.

### Phase 2 — Graph Construction (Day 4)
13. Implement `graph/spatial_graph.py` and its tests.
14. Verify Variant A has no isolated nodes.
15. Verify Variant B has no isolated nodes.
16. Inspect edge list CSVs: NORNE should connect to the next 3 nearest stations regardless of how far they are.
17. Plot a quick matplotlib scatter of lat/lon with lines drawn for edges (before folium is ready) to sanity-check graph connectivity.

### Phase 3 — GNN Implementation (Days 5–6)
18. Implement `gnn/models.py` (GraphSAGEStationModel first, GAT second).
19. Unit-test forward pass shapes.
20. Implement `gnn/trainer.py`.
21. Run GraphSAGE on Variant A. Verify loss decreases. Check embedding output shape (13, 16).
22. Run all 4 model/variant combinations.
23. Implement `gnn/embeddings.py`. Run PCA projections.

### Phase 4 — Analysis (Day 7)
24. Implement `analysis/clustering.py`. Run KMeans k=3. Inspect which stations cluster together. Expect a "North Sea southern" cluster, a "North Sea central" cluster, and a "Norwegian Sea" cluster.
25. Implement `analysis/lag_analysis.py`. Inspect bearing sanity check table. Expect physically credible lags for nearby station pairs.
26. Implement `analysis/comparison.py`. Compare distance-kNN vs. correlation-kNN embeddings.

### Phase 5 — Visualization (Day 8)
27. Implement `visualization/map_plot.py`. Open HTML in browser. Verify all 13 stations show as circles in the correct geographic locations. Verify edges connect the correct kNN neighbors.
28. Implement `visualization/heatmaps.py`. Inspect all heatmaps.
29. Implement `visualization/embedding_plot.py`. Verify station labels appear on 2D scatter.

### Phase 6 — Reports and Orchestrator (Day 9)
30. Implement `reports/generator.py`.
31. Implement `main_spatial.py` orchestrator.
32. Run full end-to-end pipeline.
33. Write `test_end_to_end.py`.

### Phase 7 — Temporal Extension (Future Phase 2, out of scope for initial build)
34. Upgrade node features to per-season statistics (4 seasons × 12 features = 48 columns per node).
35. Implement T-GCN (Temporal Graph Convolutional Network) or DCRNN as a temporal GNN replacement.
36. Use time-windowed alignment (e.g., rolling 30-day windows) to study how cross-station relationships evolve over time.
37. Model the time series directly as node input (sequence of length T) rather than summary statistics.

---

## Appendix A — Tensor Shape Reference

| Tensor | Shape | dtype | Notes |
|--------|-------|-------|-------|
| X (node features, raw) | (13, 12) | float64 (pandas) | Before standardization |
| X (node features, scaled) | (13, 12) | float32 (torch) | GNN input |
| A (adjacency, dense) | (13, 13) | float32 (torch) | For GNN forward pass |
| edge_index | (2, E) | int64/long (torch) | E = number of directed edges ≤ 78 |
| edge_attr | (E,) | float32 (torch) | Edge weights, ∈ (0, 1] |
| z (embeddings) | (13, 16) | float32 (torch) | GNN output, embedding_dim=16 |
| x_hat (reconstruction) | (13, 12) | float32 (torch) | Decoder output |
| distance_matrix | (13, 13) | float64 (pandas) | km, symmetric, zero diagonal |
| correlation_matrix | (13, 13) | float64 (pandas) | per feature, ∈ [−1, 1] |
| best_lag | (13, 13) | int64 (pandas) | ∈ [−6, 6] |
| best_lag_strength | (13, 13) | float64 (pandas) | ∈ [−1, 1] |
| PCA/t-SNE/UMAP coords | (13, 2) | float64 (numpy) | 2D projection |

---

## Appendix B — Station Integer Index Mapping

The `station_to_idx` dict determines how station names map to integer node indices throughout the pipeline. This mapping must be consistent across all files.

```
0: BRAGE
1: GJOAFELTET
2: GRANEFELTET
3: HEIDRUN
4: KVITEBJORNFELTET
5: NORNE
6: OSEBERG_C
7: OSEBERG_SOR
8: SLEIPNER_A
9: SNORRE_B
10: STATFJORD_A
11: TROLL_A
12: VISUNDFELTET
```

This mapping is saved to `data/processed/station_index_map.json` at the start of graph construction and must be loaded by every subsequent module that references node indices (trainer.py, embeddings.py, clustering.py, embedding_plot.py).

---

## Appendix C — Expected Distance Matrix Summary

Approximate distances (km) between key station pairs for validation:

| Pair | Expected Distance (km) |
|------|----------------------|
| OSEBERG_C ↔ OSEBERG_SOR | ~20–30 |
| BRAGE ↔ OSEBERG_C | ~80–100 |
| TROLL_A ↔ BRAGE | ~90–110 |
| SNORRE_B ↔ KVITEBJORNFELTET | ~40–70 |
| STATFJORD_A ↔ SNORRE_B | ~50–80 |
| HEIDRUN ↔ NORNE | ~120–150 |
| SLEIPNER_A ↔ NORNE | ~800–900 |
| SLEIPNER_A ↔ HEIDRUN | ~750–850 |

If your computed distance matrix deviates from these by > 50 km, re-verify the coordinates.

---

*End of Blueprint. This document contains all architectural, mathematical, data-format, and implementation decisions required to build the spatial GNN pipeline as a continuation of the existing node-level GNN work. No additional design decisions are required from the implementing agent.*

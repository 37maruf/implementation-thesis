# Bangladesh Vegetable Crop Yield Prediction — Deployment App

Streamlit **inference-only** app for the trained ST-GNN + Temporal
Transformer hybrid model (61 districts × 8 crops × 11 years, 2014–2024).

This app does **not** retrain, does **not** modify the architecture, and
does **not** fit a new scaler on user input — it loads the exact trained
weights, scalers, and graph exported from the training notebook and runs
`model.eval()` + `torch.no_grad()` inference.

**Flat layout, no subfolders.** All files live directly in the repo root
— this matches how GitHub's web "Add file → Upload files" flow uploads
things (it doesn't reliably preserve folder structure), so there's no
`src/`, `models/`, or `data/` folder to get wrong.

---

## Repo contents (everything at root, next to app.py)

```
app.py                       # Streamlit UI
requirements.txt
README.md

config.py                    # loads deployment_config.json + graph.pkl
graph.py                     # district adjacency graph tensors
feature_engineering.py       # reproduces training's Cell 4 formulas
preprocessing.py             # scaler + model loading (no fitting/training)
stgnn_model.py                # STGNNv9 architecture (exact copy of training Cell 7)
transformer_model.py          # TemporalYieldTransformer (exact copy of training Cell 10)
inference.py                  # orchestrates the full hybrid pipeline

deployment_config.json       # feature order, encodings, y_mean/y_std,
                              # architecture hyperparams, deployment alpha
graph.pkl                    # district adjacency + edge_index arrays
historical_data.csv          # raw (Crop, District, Year, features, Yield)
                              # — used to build temporal & spatial lag
                              #   features for any prediction

stgnn_fold1.pt … stgnn_fold5.pt
transformer_fold1.pt … transformer_fold5.pt
scaler_fold1.pkl … scaler_fold5.pkl
```

All 5 folds have a complete artifact set. `config.py` checks this at
startup and will automatically fall back to whichever folds are complete
(with a sidebar warning) if any file is ever missing later.

## Setup

```bash
pip install -r requirements.txt
```

`torch` and `torch-geometric` wheels are platform/Python-version
specific. `requirements.txt` pins the CPU-only build via
`--extra-index-url https://download.pytorch.org/whl/cpu` with
`torch==2.9.0+cpu` — confirmed available for the Python 3.14 runtime
Streamlit Community Cloud uses by default. If your host uses a different
Python version and this pin fails, the build log will list every version
actually available on that index for your Python ABI — repin `torch` in
`requirements.txt` to one of those.

## Run

```bash
streamlit run app.py
```

## Deploying on Streamlit Community Cloud

1. Push every file above to a GitHub repo (flat, no subfolders needed).
2. On share.streamlit.io, "New app" → pick the repo/branch → set
   **Main file path** to `app.py`.
3. Deploy. If it fails, open **Manage app** to see the real build log —
   partial/failed installs can get cached, so use **Reboot app** after
   pushing any fix rather than waiting for auto-redeploy.

## Inference pipeline (exactly as specified)

```
user input (Crop, District, Year, 10 raw environmental values)
    ↓
raw feature construction
    ↓
historical data retrieval (historical_data.csv — same crop, all districts,
    trailing window of years ending at the selected year)
    ↓
exact feature engineering (temporal lags/rolling, spatial lags via
    ADJACENCY, all Cell 4 engineered indices — same formulas as training)
    ↓
exact feature ordering (ALL_FEATURES from deployment_config.json)
    ↓
same per-fold StandardScaler (loaded from disk, never refit)
    ↓
ST-GNN inference (full 61-district graph, per-timestep GAT + GRU)
    +
Temporal Transformer inference (full sequence + attention pooling)
    ↓  (both averaged across available CV folds — an "Ensemble Avg", as in training)
alpha-weighted hybrid fusion (fixed deployment_alpha = 0.53, never
    re-optimized on the fly)
    ↓
inverse target normalization (pred * y_std_all + y_mean_all)
    ↓
Streamlit result
```

### A note on "Year"

The ST-GNN and Transformer were trained on a fixed 11-year window
(2014–2024), always predicting the yield of the **last** year in that
window. Selecting **Year = 2024** reproduces training's exact input shape
and is the most directly comparable to the reported R²/MAE/RMSE metrics.
Selecting an earlier year uses a shorter trailing window (there's no data
before 2014) — the architecture handles this fine (GRU/attention pooling
both support variable-length sequences), but predictions for years far
from 2024 are less well-supported by what the model saw in training. The
app shows a caption noting the window length used for each prediction.

### Reported metrics (from training, never recomputed live)

| Model | OOF R² | OOF MAE | OOF RMSE |
|---|---|---|---|
| ST-GNN | 0.872 | 0.670 | 0.917 |
| Transformer | 0.867 | 0.660 | 0.933 |
| Hybrid (nested LOFO) | 0.891 | 0.599 | 0.846 |

`Yield` is defined as `Production (M.Ton) / Area (Acres)`, so predictions
are reported in **M.Ton / Acre**.

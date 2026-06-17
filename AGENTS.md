# AGENTS.md

## Pipeline (must run in order)

```
01_eda.py → 02_train_baselines.py → 03_train_hybrid.py → 04_prediction_visualization.py → 05_final_report.py
```

Each script depends on outputs from the previous one. `01_eda.py` downloads and preprocesses the Kaggle MIT-BIH dataset; the others load from `data/processed/`.

After training, launch the Streamlit web app: `streamlit run app.py` (opens at http://localhost:8501)

## Dataset

- **MIT-BIH Arrhythmia Database** from Kaggle: `shayanfazeli/heartbeat`
- 87,554 train / 21,892 test samples, 187 timesteps, 1 channel
- 5 classes: N (0), S (1), V/PVC (2), F (3), Q (4) — **83% class imbalance** (majority N)
- Raw CSVs go in `data/raw/`, processed numpy arrays in `data/processed/`

## Commands

```powershell
# Setup
python -m venv venv; venv\Scripts\activate
pip install -r requirements.txt
kaggle datasets download -d shayanfazeli/heartbeat -p data/raw --unzip

# Verify setup (run first - catches config issues before training)
python 00_check_setup.py

# Run full pipeline
python 01_eda.py
python 02_train_baselines.py
python 03_train_hybrid.py
python 04_prediction_visualization.py
python 05_final_report.py
```

## Key facts

- **Framework**: TensorFlow 2.13 + Keras (no pyproject.toml, no setup.py)
- **Module loading**: Every script does `sys.path.append('src')` — not installed as a package
- **Input shape**: `(187, 1)` — scripts call `reshape_for_cnn()` to add channel dim
- **Random seeds**: `np.random.seed(42)` and `tf.random.set_seed(42)` in every training script
- **Class weights**: `compute_class_weight('balanced', ...)` via `get_class_weights()` — passed as `class_weight` to `model.fit()`
- **Validation split**: 80/20 stratified via `create_validation_split()` (from `train_test_split`)
- **Memory**: `tf.keras.backend.clear_session()` called after each baseline model in `02_train_baselines.py`

## Training params (CPU-optimized)

| Script | Models | Epochs | Batch | EarlyStopping patience |
|--------|--------|--------|-------|------------------------|
| `02_train_baselines.py` | simple_rnn, lstm, gru, cnn, transformer | 15 | 128 | 3 |
| `03_train_hybrid.py` | hybrid | 20 | 128 | 4 |

All models built via `get_model(name)` factory in `src/models.py`, auto-compiled with Adam (lr=0.001), sparse categorical crossentropy, accuracy/precision/recall metrics.
- Baselines train on stratified subset (~20k samples) — hybrid uses full data

## Output structure

```
results/figures/      — PNG visualizations (class dist, waveforms, training curves, confusion matrix, attention, per-class metrics)
results/metrics/      — CSV: per-model history + comparison tables, JSON: hybrid_results.json
models/saved_models/  — Saved Keras .h5 weights via ModelCheckpoint (save_best_only) + hybrid_final_model.h5
```

## Gotchas

- `04_prediction_visualization.py` loads `models/saved_models/hybrid_final_model.h5` — must run `03_train_hybrid.py` first (which explicitly saves it alongside the checkpoint `hybrid_best.h5`)
- `03_train_hybrid.py` saves results as `results/metrics/hybrid_results.json` (not CSV) and writes per-class metrics figures
- No tests, no CI, no linting, no typechecking exist in this repo
- .gitignore excludes `*.csv`, `*.npy`, `data/raw/`, `data/processed/`, `models/saved_models/*.h5`, `models/saved_models/*.keras`
- The Streamlit app (`app.py`) falls back to `hybrid_best.h5` or `hybrid_final_model.keras` if `hybrid_final_model.h5` not found
- **CUDA OOM**: If GPU memory runs out, reduce `BATCH_SIZE` to 64 and `EPOCHS` to 50 in training scripts
- `04_prediction_visualization.py` does NOT extract attention weights — it visualizes predictions/confidence only

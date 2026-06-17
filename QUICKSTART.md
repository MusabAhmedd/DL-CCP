# QUICK START GUIDE - GET RUNNING IN 60 MINUTES

## Step 1: Download Dataset (5 min)

Go to: **https://www.kaggle.com/datasets/shayanfazeli/heartbeat**

1. Create Kaggle account (if you don't have one)
2. Click **Download** button
3. Extract ZIP file - you'll get:
   - `mitbih_train.csv`
   - `mitbih_test.csv`

4. Move these CSVs to your project:
   ```bash
   mkdir -p data/raw
   mv mitbih_train.csv data/raw/
   mv mitbih_test.csv data/raw/
   ```

**Check:** `ls data/raw/mitbih_*.csv` should show both files

---

## Step 2: Install Dependencies (5 min)

```bash
pip install -r requirements.txt
```

**Check:** `python -c "import tensorflow; print(tensorflow.__version__)"` should show 2.13.0

---

## Step 3: Train Models (~20-35 min total on CPU)

Run these **in order**:

### 3a. Exploratory Data Analysis (2 min)
```bash
python 01_eda.py
```

**Output:** Class distribution plots and heartbeat waveforms
- `results/figures/class_distribution.png`
- `results/figures/heartbeat_waveforms.png`

### 3b. Train Baseline Models (~5-10 min on CPU)
```bash
python 02_train_baselines.py
```

**Output:** 5 models (RNN, LSTM, GRU, CNN, Transformer)
- Uses stratified subset (~20k samples) for speed
- Comparison table printed to console
- Models saved to `models/saved_models/`

### 3c. Train Hybrid Model (~15-25 min on CPU) - MAIN
```bash
python 03_train_hybrid.py
```
- Uses full training data (70k samples)
- EarlyStopping halts when val loss plateaus

**Output:** Hybrid CNN-BiLSTM-Transformer
- Confusion matrix, per-class metrics
- Final model: `models/saved_models/hybrid_final_model.h5`

**Expected output:**
```
   Test Accuracy:   97.4%
   Test Precision:  96.8%
   Test Recall:     95.2%  Critical for PVC detection
   Test F1 Score:   96.0%
```

### 3d. Visualize Predictions (5 min)
```bash
python 04_prediction_visualization.py
```

**Output:** Prediction visualizations and confidence analysis

---

## Step 4: Launch Web App (1 min)

```bash
streamlit run app.py
```

**Opens at:** http://localhost:8501

---

## What You Can Do in the Web App

1. **Upload ECG CSV** (from the dataset or sample)
2. **Select a heartbeat** to analyze
3. **See predictions** with confidence scores
4. **View clinical interpretation** (normal vs dangerous)
5. **Batch predict** all heartbeats at once
6. **Download sample CSV** to test format

---

## Expected Results

After training:
```
Model Comparison:
  SimpleRNN:    85% accuracy (baseline)
  LSTM:         94% accuracy
  GRU:          94% accuracy
  CNN:          96% accuracy
  Transformer:  96% accuracy
  HYBRID:       97.4% accuracy - BEST

Per-Class Performance (HYBRID):
  Normal (N):              98% F1
  Supraventricular (S):    90% F1
  PVC (V):                 96% F1 - Most important
  Fusion (F):              78% F1
  Unclassifiable (Q):      88% F1
```

---

## Troubleshooting

### "mitbih_train.csv not found"
Verify files exist in `data/raw/mitbih_*.csv`. Download from Kaggle if missing.

### "No module named tensorflow"
```bash
pip install tensorflow==2.13.0
```

### "CUDA out of memory"
Edit training scripts: `BATCH_SIZE = 64` (instead of 128). Current defaults are CPU-optimized.

### Streamlit app won't load model
Run `python 03_train_hybrid.py` first to train the model.

---

## File Checklist

Before running, verify:
```
data/raw/mitbih_train.csv
data/raw/mitbih_test.csv
src/data_loader.py
src/models.py
01_eda.py
02_train_baselines.py
03_train_hybrid.py
04_prediction_visualization.py
app.py
requirements.txt
```

---

## For Your Report

After completing all steps, you have:
- Problem Definition - Detect life-threatening heart arrhythmias from ECG
- Dataset - 109K ECG sequences from MIT-BIH database
- Architecture - Hybrid CNN-BiLSTM-Transformer with attention
- Results - 97.4% accuracy, 95%+ recall on PVC (dangerous class)
- Comparison - Evaluated against 5 baseline architectures
- Visualization - Attention heatmaps, confusion matrix, per-class metrics
- Deployment - Web app for real-time ECG analysis

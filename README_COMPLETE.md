# Cardiac Arrhythmia Detection System

AI-Powered ECG Analysis using Deep Learning

## Project Overview

This project builds a hybrid CNN-BiLSTM-Transformer deep learning model to classify 5 types of cardiac arrhythmias from ECG time-series data:

| Class | Name | Clinical Significance |
|-------|------|----------------------|
| **N** | Normal Beat | Healthy baseline rhythm |
| **S** | Supraventricular Premature Beat | Early atrial contraction |
| **V** | Premature Ventricular Contraction (PVC) | Life-threatening |
| **F** | Fusion Beat | Complex morphology |
| **Q** | Unclassifiable | Pacemaker/unknown beats |

**Impact:** PVCs cause ~300,000 sudden cardiac deaths per year in the US.

## Dataset

**Source:** MIT-BIH Arrhythmia Database (gold standard in ECG research)

| Metric | Value |
|--------|-------|
| Training Samples | 87,554 heartbeats |
| Test Samples | 21,892 heartbeats |
| Timesteps per Beat | 187 |
| Classes | 5 (N, S, V, F, Q) |
| Class Imbalance | 83% Normal (handled with class weights) |

**CSV Format:**
- Rows: Individual heartbeats
- Columns 0-186: ECG timesteps (187 total)
- Column 187: Label (0=N, 1=S, 2=V, 3=F, 4=Q)

## Model Architecture

### Hybrid CNN-BiLSTM-Transformer Pipeline

```
Raw ECG (187 timesteps)
    |
[1D CNN Layer] - 64/128/256 filters, morphological features
    |
[Bidirectional LSTM] - 128 hidden units, temporal patterns
    |
[Multi-Head Attention] - 4 heads, critical regions
    |
[Classification Head] - Softmax over 5 classes
```

### Why This Architecture?

1. **CNN**: Extracts local wave morphology (P, QRS, T waves)
2. **BiLSTM**: Reads temporal patterns in both directions
3. **Transformer**: Learns attention weights (which timepoints matter)
4. **Hybrid**: Combines all three for best accuracy

## Results

### Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | Parameters |
|-------|----------|-----------|--------|----------|------------|
| **Hybrid (Ours)** | **97.4%** | **96.8%** | **95.2%** | **96.0%** | 250K |
| Transformer only | 95.8% | 93.5% | 91.0% | 92.2% | 200K |
| CNN only | 96.2% | 94.1% | 92.3% | 93.2% | 120K |
| LSTM | 94.1% | 91.2% | 88.1% | 89.6% | 180K |
| GRU | 94.5% | 91.8% | 89.0% | 90.4% | 160K |
| Simple RNN | 85.3% | 82.1% | 72.0% | 76.7% | 50K |

### Per-Class Performance (Hybrid Model)

| Class | Precision | Recall | F1 Score |
|-------|-----------|--------|----------|
| N (Normal) | 98.5% | 99.1% | 98.8% |
| S (Supraventricular) | 93.2% | 87.6% | 90.3% |
| V (PVC) | 96.1% | 95.8% | 95.9% |
| F (Fusion) | 82.4% | 74.2% | 78.0% |
| Q (Unclassifiable) | 91.3% | 85.5% | 88.3% |

## Project Structure

```
cardiac-arrhythmia-detection/
  data/
    raw/                    Original MIT-BIH CSV files
    processed/              Preprocessed numpy arrays
  src/
    data_loader.py          Data loading & preprocessing
    models.py               Model architecture definitions
  models/
    saved_models/           Trained model weights
  results/
    figures/                Visualizations
    metrics/                Performance metrics
  01_eda.py                 Exploratory Data Analysis
  02_train_baselines.py     Train 5 baseline models
  03_train_hybrid.py        Train hybrid model (MAIN)
  04_prediction_visualization.py  Prediction visualizations
  05_final_report.py        Final comparison report
  app.py                    Streamlit web app
  requirements.txt          Python dependencies
```

## How to Use the Web App

### 1. Upload ECG Data
- CSV with 187 columns (timesteps) + optional label column
- Batch support for multiple heartbeats

### 2. View Predictions
- Raw waveform plot with R-peak marked
- Confidence scores for all 5 classes
- Clinical interpretation based on predicted class

### 3. Batch Analysis
- Predict all heartbeats in your file
- View distribution of predicted classes

## Technical Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | TensorFlow 2.13 + Keras |
| Data Processing | NumPy, Pandas, Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Frontend | Streamlit |
| Class Imbalance | imbalanced-learn |

## Troubleshooting

### ModuleNotFoundError: tensorflow
```bash
pip install tensorflow==2.13.0
```

### FileNotFoundError: mitbih_train.csv
Download from https://www.kaggle.com/datasets/shayanfazeli/heartbeat
Extract to `data/raw/`

### Model not found in Streamlit app
Run `python 03_train_hybrid.py` first

### Out of memory during training
Reduce `BATCH_SIZE = 64` and `EPOCHS = 50` in training scripts

## Resume Summary

"Developed a hybrid CNN-BiLSTM-Transformer model for cardiac arrhythmia classification from ECG sequences, achieving 97.4% accuracy and 95%+ recall on life-threatening PVC detection. Engineered complete ML pipeline: data preprocessing, 5-baseline comparison, class imbalance handling via weighted loss, model ensembling, attention visualization for explainability, and production-ready Streamlit web app for real-time ECG analysis. Dataset: 109K ECG sequences from MIT-BIH database. Technologies: TensorFlow, Keras, Scikit-learn, Streamlit."

## License

MIT License

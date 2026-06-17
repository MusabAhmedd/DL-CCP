"""
Prediction Visualization
Visualize model predictions, confidence scores, and misclassification patterns
Note: This does NOT extract attention weights from the Transformer layer.
For true attention visualization, a custom callback or gradient-based method is needed.
"""
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

sys.path.append('src')
from data_loader import (load_processed_data, normalize_data, reshape_for_cnn,
                         create_validation_split, CLASS_NAMES)
from models import get_model

import tensorflow as tf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("="*70)
print("PREDICTION VISUALIZATION")
print("="*70)

print("\nLoading data...")
X_train, y_train, X_test, y_test = load_processed_data()

print("Preprocessing...")
X_train_norm, X_test_norm, scaler = normalize_data(X_train, X_test)
X_train_cnn, X_test_cnn = reshape_for_cnn(X_train_norm, X_test_norm)

print("\nBuilding hybrid model and loading weights...")
weights_path = 'models/saved_models/hybrid_final_model.h5'

if not os.path.exists(weights_path):
    weights_path = 'models/saved_models/hybrid_weights_only.weights.h5'
    if not os.path.exists(weights_path):
        print(f"Model weights not found. Please train the model first: python 03_train_hybrid.py")
        sys.exit(1)

model = get_model('hybrid')
model.load_weights(weights_path)
print(f"Model built and weights loaded from {weights_path}")

os.makedirs('results/figures', exist_ok=True)

print("\nCreating prediction visualizations per class...")

fig, axes = plt.subplots(5, 2, figsize=(16, 14))

for class_id in range(5):
    sample_idx = np.where(y_test == class_id)[0][0]
    ecg_sample = X_test_cnn[sample_idx:sample_idx+1]

    prediction = model.predict(ecg_sample, verbose=0)
    pred_class = np.argmax(prediction[0])
    confidence = prediction[0][pred_class]

    ax = axes[class_id, 0]
    ax.plot(ecg_sample[0, :, 0], linewidth=2, color='#3498db')
    ax.fill_between(range(187), ecg_sample[0, :, 0], alpha=0.2, color='#3498db')

    r_peak_idx = np.argmax(ecg_sample[0, :, 0])
    ax.axvline(r_peak_idx, color='red', linestyle='--', linewidth=2, alpha=0.6)

    ax.set_title(f'Class {class_id}: {CLASS_NAMES[class_id].split("(")[0].strip()}\n'
                f'Predicted: {CLASS_NAMES[pred_class].split("(")[0].strip()} ({confidence*100:.1f}%)',
                fontweight='bold', fontsize=11)
    ax.set_ylabel('ECG Amplitude', fontweight='bold')
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 187)

    ax = axes[class_id, 1]

    class_names_short = [CLASS_NAMES[i].split('(')[0].strip() for i in range(5)]
    colors = ['#2ecc71' if i == pred_class else '#e74c3c' if i == class_id else '#95a5a6'
              for i in range(5)]

    bars = ax.bar(class_names_short, prediction[0] * 100, color=colors, edgecolor='black', alpha=0.7)

    for i, (bar, conf) in enumerate(zip(bars, prediction[0] * 100)):
        ax.text(bar.get_x() + bar.get_width()/2., conf + 1,
               f'{conf:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax.set_ylabel('Confidence (%)', fontweight='bold')
    ax.set_title(f'Prediction Scores', fontweight='bold', fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)

plt.suptitle('Prediction Visualization: ECG Waveforms & Predictions per Class',
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('results/figures/prediction_visualizations.png', dpi=300, bbox_inches='tight')
print("Saved: results/figures/prediction_visualizations.png")
plt.close()

print("Creating class confidence analysis...")

class_confidences = {c: [] for c in range(5)}

n_samples = min(1000, len(X_test_cnn))
preds = model.predict(X_test_cnn[:n_samples], verbose=0)

for idx in range(n_samples):
    actual_class = int(y_test[idx])
    confidence = preds[idx][actual_class]
    class_confidences[actual_class].append(confidence)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

mean_conf = []
std_conf = []
for c in range(5):
    if len(class_confidences[c]) > 0:
        mean_conf.append(np.mean(class_confidences[c]))
        std_conf.append(np.std(class_confidences[c]))
    else:
        mean_conf.append(0.0)
        std_conf.append(0.0)

class_names_short = [CLASS_NAMES[i].split('(')[0].strip() for i in range(5)]

axes[0].bar(class_names_short, mean_conf, yerr=std_conf,
           color=['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#95a5a6'],
           edgecolor='black', alpha=0.7, capsize=10)

for i, (m, s) in enumerate(zip(mean_conf, std_conf)):
    axes[0].text(i, m + s + 0.02, f'{m:.3f}', ha='center', fontweight='bold')

axes[0].set_ylabel('Mean Confidence', fontweight='bold')
axes[0].set_title('Model Confidence per Actual Class', fontweight='bold', fontsize=12)
axes[0].set_ylim(0, 1.1)
axes[0].grid(axis='y', alpha=0.3)

data_for_violin = [class_confidences[c] if len(class_confidences[c]) > 0 else [0.0] for c in range(5)]

parts = axes[1].violinplot(data_for_violin, positions=range(5), showmeans=True, showmedians=True)

axes[1].set_xticks(range(5))
axes[1].set_xticklabels(class_names_short)
axes[1].set_ylabel('Confidence Distribution', fontweight='bold')
axes[1].set_title('Confidence Distribution per Class', fontweight='bold', fontsize=12)
axes[1].set_ylim(0, 1.1)
axes[1].grid(axis='y', alpha=0.3)

plt.suptitle('Model Confidence Analysis on Test Set', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('results/figures/confidence_analysis.png', dpi=300, bbox_inches='tight')
print("Saved: results/figures/confidence_analysis.png")
plt.close()

print("Creating misclassification patterns...")

from sklearn.metrics import confusion_matrix

y_test_pred = np.argmax(model.predict(X_test_cnn, verbose=0), axis=1)
cm = confusion_matrix(y_test, y_test_pred)

fig, ax = plt.subplots(figsize=(10, 8))

class_labels = [CLASS_NAMES[i].split('(')[0].strip() for i in range(5)]
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn', xticklabels=class_labels,
            yticklabels=class_labels, ax=ax, cbar_kws={'label': 'Count'})

ax.set_title('Confusion Matrix - Where Model Fails', fontsize=14, fontweight='bold')
ax.set_ylabel('True Class', fontweight='bold')
ax.set_xlabel('Predicted Class', fontweight='bold')

plt.tight_layout()
plt.savefig('results/figures/misclassification_matrix.png', dpi=300, bbox_inches='tight')
print("Saved: results/figures/misclassification_matrix.png")
plt.close()

print("\nAnalyzing prediction confidence...")

predictions = model.predict(X_test_cnn[:500], verbose=0)
max_confs = np.max(predictions, axis=1)
pred_classes = np.argmax(predictions, axis=1)

most_conf_idx = np.argmax(max_confs)
print(f"\nMost Confident Prediction:")
print(f"   Index: {most_conf_idx}")
print(f"   Confidence: {max_confs[most_conf_idx]*100:.2f}%")
print(f"   Predicted Class: {CLASS_NAMES[pred_classes[most_conf_idx]]}")
print(f"   Actual Class: {CLASS_NAMES[y_test[most_conf_idx]]}")

least_conf_idx = np.argmin(max_confs)
print(f"\nLeast Confident Prediction:")
print(f"   Index: {least_conf_idx}")
print(f"   Confidence: {max_confs[least_conf_idx]*100:.2f}%")
print(f"   Predicted Class: {CLASS_NAMES[pred_classes[least_conf_idx]]}")
print(f"   Actual Class: {CLASS_NAMES[y_test[least_conf_idx]]}")

print("\n" + "="*70)
print("PREDICTION & CONFIDENCE SUMMARY")
print("="*70)

print("\nPrediction Confidence Statistics:")
print(f"   Mean:     {np.mean(max_confs)*100:.2f}%")
print(f"   Median:   {np.median(max_confs)*100:.2f}%")
print(f"   Std Dev:  {np.std(max_confs)*100:.2f}%")
print(f"   Min:      {np.min(max_confs)*100:.2f}%")
print(f"   Max:      {np.max(max_confs)*100:.2f}%")

print("\n" + "="*70)
print("PREDICTION VISUALIZATION COMPLETE")
print("="*70)
print("\nGenerated Figures:")
print("   1. results/figures/prediction_visualizations.png")
print("   2. results/figures/confidence_analysis.png")
print("   3. results/figures/misclassification_matrix.png")
print("\nNext step: Launch the web app")
print("   Run: streamlit run app.py")

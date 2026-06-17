"""
Train the Hybrid CNN-BiLSTM-Transformer model
This is the MAIN model that should outperform all baselines
"""
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import json
import joblib
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score

sys.path.append('src')
from data_loader import (load_processed_data, normalize_data, reshape_for_cnn,
                         get_class_weights, create_validation_split, CLASS_NAMES)
from models import get_model

import tensorflow as tf
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("="*70)
print("HYBRID CNN-BiLSTM-TRANSFORMER MODEL TRAINING")
print("="*70)

print("\nLoading data...")
X_train, y_train, X_test, y_test = load_processed_data()

print("Preprocessing...")
X_train_norm, X_test_norm, scaler = normalize_data(X_train, X_test)
X_train_cnn, X_test_cnn = reshape_for_cnn(X_train_norm, X_test_norm)

# Save scaler for inference
os.makedirs('models/saved_models', exist_ok=True)
joblib.dump(scaler, 'models/saved_models/scaler.pkl')
print("Saved scaler: models/saved_models/scaler.pkl")

print("Creating validation split...")
X_train_final, X_val, y_train_final, y_val = create_validation_split(
    X_train_cnn, y_train, val_size=0.2
)

print("Computing class weights...")
class_weights = get_class_weights(y_train)
print("Class weights:", {k: f"{v:.2f}" for k, v in class_weights.items()})

print("\nData shapes:")
print(f"   Training:   {X_train_final.shape}")
print(f"   Validation: {X_val.shape}")
print(f"   Test:       {X_test_cnn.shape}")

EPOCHS = 20          # EarlyStopping will stop sooner; hybrid on full data
BATCH_SIZE = 128     # Larger batch = fewer updates/epoch = faster on CPU
MODEL_NAME = 'hybrid'

os.makedirs('models/saved_models', exist_ok=True)
os.makedirs('results/metrics', exist_ok=True)

print("\n" + "="*70)
print(f"Training {MODEL_NAME.upper()}")
print("="*70)

model = get_model('hybrid')
print(f"\nModel architecture:")
model.summary()
print(f"\nTotal parameters: {model.count_params():,}")

callbacks = [
    EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ModelCheckpoint(
        filepath=f'models/saved_models/{MODEL_NAME}_best.keras',
        monitor='val_accuracy', save_best_only=True, verbose=1
    )
]

print(f"\nTraining started at {datetime.now().strftime('%H:%M:%S')}")

history = model.fit(
    X_train_final, y_train_final,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

print(f"\nEvaluating {MODEL_NAME.upper()}...")
train_loss, train_acc = model.evaluate(X_train_final, y_train_final, verbose=0)
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
test_loss, test_acc = model.evaluate(X_test_cnn, y_test, verbose=0)

y_train_pred = np.argmax(model.predict(X_train_final, verbose=0), axis=1)
y_val_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
y_test_pred = np.argmax(model.predict(X_test_cnn, verbose=0), axis=1)

train_prec = precision_score(y_train_final, y_train_pred, average='weighted', zero_division=0)
val_prec = precision_score(y_val, y_val_pred, average='weighted', zero_division=0)
test_prec = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
train_rec = recall_score(y_train_final, y_train_pred, average='weighted', zero_division=0)
val_rec = recall_score(y_val, y_val_pred, average='weighted', zero_division=0)
test_rec = recall_score(y_test, y_test_pred, average='weighted', zero_division=0)
train_f1 = f1_score(y_train_final, y_train_pred, average='weighted', zero_division=0)
val_f1 = f1_score(y_val, y_val_pred, average='weighted', zero_division=0)
test_f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)

print(f"\n{MODEL_NAME.upper()} Results:")
print(f"   Train Accuracy:  {train_acc*100:.2f}%")
print(f"   Val Accuracy:    {val_acc*100:.2f}%")
print(f"   Test Accuracy:   {test_acc*100:.2f}%")
print(f"   Test Precision:  {test_prec*100:.2f}%")
print(f"   Test Recall:     {test_rec*100:.2f}%")
print(f"   Test F1 Score:   {test_f1*100:.2f}%")

print("\n" + "="*70)
print("DETAILED METRICS - PER CLASS")
print("="*70)

y_test_pred = np.argmax(model.predict(X_test_cnn), axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred,
                          target_names=[CLASS_NAMES[i] for i in range(5)],
                          digits=4))

cm = confusion_matrix(y_test, y_test_pred)
print("\nConfusion Matrix:")
print(cm)

history_df = pd.DataFrame(history.history)
history_df.to_csv(f'results/metrics/{MODEL_NAME}_history.csv', index=False)

print(f"\nCreating training curves...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
axes[0].set_title(f'{MODEL_NAME.upper()} - Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(history.history['loss'], label='Train', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
axes[1].set_title(f'{MODEL_NAME.upper()} - Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'results/figures/{MODEL_NAME}_training_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: results/figures/{MODEL_NAME}_training_curves.png")

print(f"Creating confusion matrix visualization...")
fig, ax = plt.subplots(figsize=(10, 8))

class_labels = [CLASS_NAMES[i].split('(')[0].strip() for i in range(5)]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels,
            yticklabels=class_labels, ax=ax, cbar_kws={'label': 'Count'})

ax.set_title(f'{MODEL_NAME.upper()} - Confusion Matrix', fontsize=14, fontweight='bold')
ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(f'results/figures/{MODEL_NAME}_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: results/figures/{MODEL_NAME}_confusion_matrix.png")

print(f"Creating per-class metrics visualization...")

from sklearn.metrics import precision_recall_fscore_support

precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_test_pred)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

x_pos = np.arange(5)
class_labels = [CLASS_NAMES[i].split('(')[0].strip() for i in range(5)]

axes[0].bar(x_pos, precision * 100, color='steelblue', edgecolor='black', alpha=0.7)
axes[0].set_ylabel('Precision (%)', fontweight='bold')
axes[0].set_title('Precision by Class', fontsize=12, fontweight='bold')
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(class_labels, rotation=45, ha='right')
axes[0].set_ylim(0, 105)
axes[0].grid(axis='y', alpha=0.3)
for i, v in enumerate(precision * 100):
    axes[0].text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=9)

axes[1].bar(x_pos, recall * 100, color='coral', edgecolor='black', alpha=0.7)
axes[1].set_ylabel('Recall (%)', fontweight='bold')
axes[1].set_title('Recall by Class', fontsize=12, fontweight='bold')
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(class_labels, rotation=45, ha='right')
axes[1].set_ylim(0, 105)
axes[1].grid(axis='y', alpha=0.3)
for i, v in enumerate(recall * 100):
    axes[1].text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=9)

axes[2].bar(x_pos, f1 * 100, color='lightgreen', edgecolor='black', alpha=0.7)
axes[2].set_ylabel('F1 Score (%)', fontweight='bold')
axes[2].set_title('F1 Score by Class', fontsize=12, fontweight='bold')
axes[2].set_xticks(x_pos)
axes[2].set_xticklabels(class_labels, rotation=45, ha='right')
axes[2].set_ylim(0, 105)
axes[2].grid(axis='y', alpha=0.3)
for i, v in enumerate(f1 * 100):
    axes[2].text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=9)

plt.suptitle(f'{MODEL_NAME.upper()} - Per-Class Metrics', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(f'results/figures/{MODEL_NAME}_per_class_metrics.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: results/figures/{MODEL_NAME}_per_class_metrics.png")

results = {
    'model': MODEL_NAME,
    'params': model.count_params(),
    'train_acc': float(train_acc),
    'val_acc': float(val_acc),
    'test_acc': float(test_acc),
    'test_precision': float(test_prec),
    'test_recall': float(test_rec),
    'test_f1': float(test_f1),
    'epochs_trained': len(history.history['loss']),
    'precision_per_class': [float(p) for p in precision],
    'recall_per_class': [float(r) for r in recall],
    'f1_per_class': [float(f) for f in f1]
}

with open('results/metrics/hybrid_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nSaved results: results/metrics/hybrid_results.json")

model.save('models/saved_models/hybrid_final_model.keras')
print(f"Saved model: models/saved_models/hybrid_final_model.keras")

print("\n" + "="*70)
print("HYBRID MODEL TRAINING COMPLETE")
print("="*70)
print("\nNext step: Generate prediction visualizations")
print("   Run: python 04_prediction_visualization.py")

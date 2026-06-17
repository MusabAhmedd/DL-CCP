"""
Train all baseline models and compare performance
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

sys.path.append('src')
from data_loader import (load_processed_data, normalize_data, reshape_for_cnn, 
                         get_class_weights, create_validation_split)
from models import get_model

import tensorflow as tf
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import precision_score, recall_score, f1_score

# Set random seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("="*70)
print("BASELINE MODELS TRAINING")
print("="*70)

# ============================================================
# LOAD AND PREPARE DATA
# ============================================================
print("\nLoading data...")
X_train, y_train, X_test, y_test = load_processed_data()

print("Preprocessing...")
X_train_norm, X_test_norm, scaler = normalize_data(X_train, X_test)
X_train_cnn, X_test_cnn = reshape_for_cnn(X_train_norm, X_test_norm)

# Save scaler for inference (only once, before training loop)
os.makedirs('models/saved_models', exist_ok=True)
joblib.dump(scaler, 'models/saved_models/scaler.pkl')
print("Saved scaler: models/saved_models/scaler.pkl")

print("Creating validation split...")
X_train_final, X_val, y_train_final, y_val = create_validation_split(
    X_train_cnn, y_train, val_size=0.2
)

# Use stratified subset for baselines (~20k samples) -- speeds up training ~70%
# Hybrid model (03_train_hybrid.py) uses full data
from sklearn.model_selection import train_test_split
if len(X_train_final) > 20000:
    X_train_final, _, y_train_final, _ = train_test_split(
        X_train_final, y_train_final,
        train_size=20000, stratify=y_train_final, random_state=42
    )
    print(f"Using stratified subset: {len(X_train_final)} training samples")

print("Computing class weights...")
class_weights = get_class_weights(y_train)
print("Class weights:", {k: f"{v:.2f}" for k, v in class_weights.items()})

print("\nData shapes:")
print(f"   Training:   {X_train_final.shape}")
print(f"   Validation: {X_val.shape}")
print(f"   Test:       {X_test_cnn.shape}")

# ============================================================
# TRAINING CONFIGURATION (CPU-optimized)
# ============================================================
EPOCHS = 15          # EarlyStopping will stop sooner anyway
BATCH_SIZE = 128     # Larger batch = fewer updates/epoch = faster on CPU
MODELS_TO_TRAIN = ['simple_rnn', 'lstm', 'gru', 'cnn', 'transformer']

# Create directories
os.makedirs('models/saved_models', exist_ok=True)
os.makedirs('results/metrics', exist_ok=True)

# Store results
results = []

# ============================================================
# TRAIN EACH BASELINE MODEL
# ============================================================
for model_name in MODELS_TO_TRAIN:
    print("\n" + "="*70)
    print(f"Training {model_name.upper()}")
    print("="*70)
    
    # Build model
    model = get_model(model_name)
    print(f"\nModel architecture:")
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=f'models/saved_models/{model_name}_best.keras',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train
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
    
    # Evaluate
    print(f"\nEvaluating {model_name.upper()}...")
    train_loss, train_acc = model.evaluate(X_train_final, y_train_final, verbose=0)
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    test_loss, test_acc = model.evaluate(X_test_cnn, y_test, verbose=0)
    
    # Compute precision, recall, F1 using sklearn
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
    
    # Store results
    result = {
        'model': model_name,
        'params': model.count_params(),
        'train_acc': train_acc,
        'val_acc': val_acc,
        'test_acc': test_acc,
        'test_precision': test_prec,
        'test_recall': test_rec,
        'test_f1': test_f1,
        'epochs_trained': len(history.history['loss'])
    }
    results.append(result)
    
    print(f"\nResults for {model_name.upper()}:")
    print(f"   Train Accuracy:  {train_acc*100:.2f}%")
    print(f"   Val Accuracy:    {val_acc*100:.2f}%")
    print(f"   Test Accuracy:   {test_acc*100:.2f}%")
    print(f"   Test Precision:  {test_prec*100:.2f}%")
    print(f"   Test Recall:     {test_rec*100:.2f}%")
    print(f"   Test F1 Score:   {test_f1*100:.2f}%")
    
    # Save training history
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(f'results/metrics/{model_name}_history.csv', index=False)
    
    # Plot training curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0].set_title(f'{model_name.upper()} - Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_title(f'{model_name.upper()} - Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'results/figures/{model_name}_training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved training curves: results/figures/{model_name}_training_curves.png")
    
    # Clear session to free memory
    tf.keras.backend.clear_session()

# ============================================================
# COMPARISON TABLE
# ============================================================
print("\n" + "="*70)
print("BASELINE MODELS COMPARISON")
print("="*70)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('test_acc', ascending=False)

print("\n" + results_df.to_string(index=False))

# Save results
results_df.to_csv('results/metrics/baseline_comparison.csv', index=False)
print("\nSaved: results/metrics/baseline_comparison.csv")

# ============================================================
# VISUALIZATION: Model Comparison
# ============================================================
print("\nCreating comparison visualization...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Test Accuracy
axes[0, 0].barh(results_df['model'], results_df['test_acc'] * 100, color='steelblue', edgecolor='black')
axes[0, 0].set_xlabel('Accuracy (%)', fontweight='bold')
axes[0, 0].set_title('Test Accuracy Comparison', fontweight='bold', fontsize=12)
axes[0, 0].grid(axis='x', alpha=0.3)
for i, v in enumerate(results_df['test_acc'] * 100):
    axes[0, 0].text(v + 0.5, i, f'{v:.2f}%', va='center', fontweight='bold')

# Precision
axes[0, 1].barh(results_df['model'], results_df['test_precision'] * 100, color='coral', edgecolor='black')
axes[0, 1].set_xlabel('Precision (%)', fontweight='bold')
axes[0, 1].set_title('Test Precision Comparison', fontweight='bold', fontsize=12)
axes[0, 1].grid(axis='x', alpha=0.3)
for i, v in enumerate(results_df['test_precision'] * 100):
    axes[0, 1].text(v + 0.5, i, f'{v:.2f}%', va='center', fontweight='bold')

# Recall
axes[1, 0].barh(results_df['model'], results_df['test_recall'] * 100, color='lightgreen', edgecolor='black')
axes[1, 0].set_xlabel('Recall (%)', fontweight='bold')
axes[1, 0].set_title('Test Recall Comparison', fontweight='bold', fontsize=12)
axes[1, 0].grid(axis='x', alpha=0.3)
for i, v in enumerate(results_df['test_recall'] * 100):
    axes[1, 0].text(v + 0.5, i, f'{v:.2f}%', va='center', fontweight='bold')

# F1 Score
axes[1, 1].barh(results_df['model'], results_df['test_f1'] * 100, color='gold', edgecolor='black')
axes[1, 1].set_xlabel('F1 Score (%)', fontweight='bold')
axes[1, 1].set_title('Test F1 Score Comparison', fontweight='bold', fontsize=12)
axes[1, 1].grid(axis='x', alpha=0.3)
for i, v in enumerate(results_df['test_f1'] * 100):
    axes[1, 1].text(v + 0.5, i, f'{v:.2f}%', va='center', fontweight='bold')

plt.suptitle('Baseline Models Performance Comparison', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('results/figures/baseline_comparison.png', dpi=300, bbox_inches='tight')
print("Saved: results/figures/baseline_comparison.png")
plt.close()

print("\n" + "="*70)
print("BASELINE TRAINING COMPLETE")
print("="*70)
print("\nNext step: Train the hybrid CNN-BiLSTM-Transformer model")
print("   Run: python 03_train_hybrid.py")

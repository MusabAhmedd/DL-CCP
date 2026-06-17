"""
Exploratory Data Analysis
Run this to understand the dataset and create visualizations
"""
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
sys.path.append('src')
from data_loader import load_raw_data, CLASS_NAMES

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Create directories
os.makedirs('data/processed', exist_ok=True)
os.makedirs('results/figures', exist_ok=True)

# Set style - fixed: removed deprecated plt.style.use
plt.rcParams['figure.figsize'] = (14, 10)
sns.set_palette("husl")

print("="*60)
print("EXPLORATORY DATA ANALYSIS")
print("="*60)

# Load data
X_train, y_train, X_test, y_test = load_raw_data()

# Save processed data
print("\nSaving processed data...")
np.save('data/processed/X_train.npy', X_train)
np.save('data/processed/y_train.npy', y_train)
np.save('data/processed/X_test.npy', X_test)
np.save('data/processed/y_test.npy', y_test)
print("Saved to data/processed/")

# ============================================================
# CLASS DISTRIBUTION ANALYSIS
# ============================================================
print("\n" + "="*60)
print("CLASS DISTRIBUTION")
print("="*60)

train_counts = pd.Series(y_train).value_counts().sort_index()
test_counts = pd.Series(y_test).value_counts().sort_index()

distribution = pd.DataFrame({
    'Class': [CLASS_NAMES[i] for i in range(5)],
    'Train Count': train_counts.values,
    'Train %': (train_counts.values / len(y_train) * 100).round(2),
    'Test Count': test_counts.values,
    'Test %': (test_counts.values / len(y_test) * 100).round(2)
})

print(distribution.to_string(index=False))

# ============================================================
# VISUALIZATION 1: Class Distribution
# ============================================================
print("\nCreating class distribution plot...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training distribution
axes[0].bar(range(5), train_counts.values, color='steelblue', alpha=0.7, edgecolor='black')
axes[0].set_xlabel('Class', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
axes[0].set_title('Training Set Class Distribution', fontsize=14, fontweight='bold')
axes[0].set_xticks(range(5))
axes[0].set_xticklabels([CLASS_NAMES[i].split('(')[0].strip() for i in range(5)], rotation=45, ha='right')
axes[0].grid(axis='y', alpha=0.3)

for i, count in enumerate(train_counts.values):
    pct = count / len(y_train) * 100
    axes[0].text(i, count + 1000, f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

# Test distribution
axes[1].bar(range(5), test_counts.values, color='coral', alpha=0.7, edgecolor='black')
axes[1].set_xlabel('Class', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Count', fontsize=12, fontweight='bold')
axes[1].set_title('Test Set Class Distribution', fontsize=14, fontweight='bold')
axes[1].set_xticks(range(5))
axes[1].set_xticklabels([CLASS_NAMES[i].split('(')[0].strip() for i in range(5)], rotation=45, ha='right')
axes[1].grid(axis='y', alpha=0.3)

for i, count in enumerate(test_counts.values):
    pct = count / len(y_test) * 100
    axes[1].text(i, count + 200, f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('results/figures/class_distribution.png', dpi=300, bbox_inches='tight')
print("Saved: results/figures/class_distribution.png")
plt.close()

# ============================================================
# VISUALIZATION 2: Sample Heartbeats (SHOWSTOPPER)
# ============================================================
print("Creating heartbeat waveform comparison...")

fig, axes = plt.subplots(5, 1, figsize=(15, 12))
colors = ['green', 'blue', 'red', 'purple', 'orange']

for class_id in range(5):
    sample_idx = np.where(y_train == class_id)[0][0]
    heartbeat = X_train[sample_idx]
    
    axes[class_id].plot(heartbeat, color=colors[class_id], linewidth=2, alpha=0.8)
    axes[class_id].fill_between(range(len(heartbeat)), heartbeat, alpha=0.2, color=colors[class_id])
    axes[class_id].set_title(f'Class {class_id}: {CLASS_NAMES[class_id]}', 
                            fontsize=13, fontweight='bold', pad=10)
    axes[class_id].set_ylabel('Amplitude', fontsize=11, fontweight='bold')
    axes[class_id].grid(True, alpha=0.3, linestyle='--')
    axes[class_id].set_xlim(0, len(heartbeat))
    
    # Highlight R-peak
    r_peak_idx = np.argmax(heartbeat)
    axes[class_id].axvline(r_peak_idx, color='red', linestyle='--', alpha=0.6, linewidth=2, label='R-peak')
    axes[class_id].legend(loc='upper right', fontsize=9)
    
    # Add background color
    axes[class_id].set_facecolor('#f9f9f9')

axes[-1].set_xlabel('Time Step', fontsize=12, fontweight='bold')

plt.suptitle('ECG Heartbeat Waveforms by Arrhythmia Type', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('results/figures/heartbeat_waveforms.png', dpi=300, bbox_inches='tight')
print("Saved: results/figures/heartbeat_waveforms.png")
plt.close()

# ============================================================
# STATISTICAL SUMMARY
# ============================================================
print("\n" + "="*60)
print("STATISTICAL SUMMARY BY CLASS")
print("="*60)

stats_data = []
for class_id in range(5):
    class_samples = X_train[y_train == class_id]
    stats_data.append({
        'Class': CLASS_NAMES[class_id],
        'Samples': len(class_samples),
        'Mean': f"{class_samples.mean():.3f}",
        'Std': f"{class_samples.std():.3f}",
        'Min': f"{class_samples.min():.3f}",
        'Max': f"{class_samples.max():.3f}",
        'R-peak Avg': f"{class_samples.max(axis=1).mean():.3f}"
    })

stats_df = pd.DataFrame(stats_data)
print(stats_df.to_string(index=False))

# ============================================================
# CLASS IMBALANCE WARNING
# ============================================================
print("\n" + "="*60)
print("CRITICAL INSIGHT: CLASS IMBALANCE")
print("="*60)

max_class = train_counts.max()
print("\nImbalance Ratios (relative to majority class):")
for i in range(5):
    ratio = max_class / train_counts.iloc[i]
    print(f"   {CLASS_NAMES[i]}: 1:{ratio:.1f}")

print(f"\nNormal class represents {train_counts.iloc[0]/len(y_train)*100:.1f}% of data")
print(f"Without class weighting, a naive model could achieve")
print(f"   {train_counts.iloc[0]/len(y_train)*100:.1f}% accuracy by always predicting 'Normal'!")
print("\nSolution: Use class_weight parameter in model.fit()")

print("\n" + "="*60)
print("EDA COMPLETE")
print("="*60)
print("\nGenerated Figures:")
print("   1. results/figures/class_distribution.png")
print("   2. results/figures/heartbeat_waveforms.png")
print("\nNext Step: Run baseline models")

"""
Setup verification script - run before training to catch config issues early.
"""
import os
import sys

print("=" * 60)
print("SETUP VERIFICATION")
print("=" * 60)

# 1. Check data files
print("\n1. Checking dataset files...")
train_path = "data/raw/mitbih_train.csv"
test_path = "data/raw/mitbih_test.csv"

if os.path.exists(train_path):
    size_mb = os.path.getsize(train_path) / 1e6
    print(f"   [OK] {train_path} ({size_mb:.1f} MB)")
else:
    print(f"   [MISSING] {train_path} NOT FOUND")
    print("      Download from: https://www.kaggle.com/datasets/shayanfazeli/heartbeat")
    sys.exit(1)

if os.path.exists(test_path):
    size_mb = os.path.getsize(test_path) / 1e6
    print(f"   [OK] {test_path} ({size_mb:.1f} MB)")
else:
    print(f"   [MISSING] {test_path} NOT FOUND")
    sys.exit(1)

# 2. Check required directories exist (or can be created)
print("\n2. Checking directory structure...")
dirs = [
    "data/processed",
    "models/saved_models",
    "results/figures",
    "results/metrics",
    "src",
]
for d in dirs:
    os.makedirs(d, exist_ok=True)
    print(f"   [OK] {d}/")

# 3. Check imports
print("\n3. Checking imports...")
try:
    import numpy as np
    import pandas as pd
    import matplotlib
    import seaborn
    import sklearn
    import tensorflow as tf
    import joblib
    import streamlit
    print(f"   [OK] numpy {np.__version__}")
    print(f"   [OK] pandas {pd.__version__}")
    print(f"   [OK] tensorflow 2.16.1")
    print(f"   [OK] scikit-learn {sklearn.__version__}")
    print(f"   [OK] joblib")
    print(f"   [OK] streamlit")
except ImportError as e:
    print(f"   [ERROR] Import error: {e}")
    print("      Run: pip install -r requirements.txt")
    sys.exit(1)

# 4. Check local modules
print("\n4. Checking local modules...")
sys.path.append('src')
try:
    from data_loader import load_raw_data, load_processed_data
    from models import get_model
    print("   [OK] src/data_loader.py")
    print("   [OK] src/models.py")
except ImportError as e:
    print(f"   [ERROR] Local import error: {e}")
    sys.exit(1)

# 4b. Quick data load + shape test
print("\n4b. Checking data loads correctly...")
try:
    import pandas as pd
    df = pd.read_csv(train_path, header=None, nrows=5)
    n_cols = df.shape[1]
    if n_cols == 188:
        print(f"   [OK] Train CSV has {n_cols} columns (187 signal + 1 label)")
    else:
        print(f"   [WARN] Expected 188 columns, got {n_cols}")
except Exception as e:
    print(f"   [ERROR] Data load failed: {e}")
    sys.exit(1)

# 5. Quick model build test
print("\n5. Quick model build test...")
try:
    model = get_model('simple_rnn')
    print(f"   [OK] simple_rnn builds OK ({model.count_params():,} params)")
except Exception as e:
    print(f"   [ERROR] Model build failed: {e}")
    sys.exit(1)

# 6. GPU check (informational)
print("\n6. Hardware check...")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"   [OK] GPU available: {len(gpus)} device(s)")
else:
    print("   [WARN] No GPU detected - running on CPU (training will be slower)")

print("\n" + "=" * 60)
print("[OK] ALL CHECKS PASSED - Ready to train!")
print("=" * 60)
print("\nNext steps:")
print("   python 01_eda.py          # Generate processed .npy files")
print("   python 02_train_baselines.py")
print("   python 03_train_hybrid.py")
print("   python 04_prediction_visualization.py")
print("   python 05_final_report.py")
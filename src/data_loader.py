"""
Data loading and preprocessing utilities
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Class name mapping
CLASS_NAMES = {
    0: 'N (Normal)',
    1: 'S (Supraventricular)',
    2: 'V (Ventricular/PVC)',
    3: 'F (Fusion)',
    4: 'Q (Unclassifiable)'
}

def load_raw_data():
    """Load raw CSV files"""
    print("Loading raw data...")
    train_df = pd.read_csv('data/raw/mitbih_train.csv', header=None)
    test_df = pd.read_csv('data/raw/mitbih_test.csv', header=None)
    
    X_train = train_df.iloc[:, :-1].values
    y_train = train_df.iloc[:, -1].values
    X_test = test_df.iloc[:, :-1].values
    y_test = test_df.iloc[:, -1].values
    
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, y_train, X_test, y_test

def load_processed_data():
    """Load preprocessed numpy files"""
    print("Loading processed data...")
    X_train = np.load('data/processed/X_train.npy')
    y_train = np.load('data/processed/y_train.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_test = np.load('data/processed/y_test.npy')
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, y_train, X_test, y_test

def normalize_data(X_train, X_test):
    """Normalize using StandardScaler"""
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train)
    X_test_norm = scaler.transform(X_test)
    return X_train_norm, X_test_norm, scaler

def reshape_for_cnn(X_train, X_test):
    """Add channel dimension for CNN"""
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    return X_train, X_test

def get_class_weights(y_train):
    """Calculate balanced class weights"""
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    return dict(zip(classes, weights))

def create_validation_split(X_train, y_train, val_size=0.2, random_state=42):
    """Split into train and validation"""
    return train_test_split(X_train, y_train, 
                           test_size=val_size, 
                           random_state=random_state,
                           stratify=y_train)

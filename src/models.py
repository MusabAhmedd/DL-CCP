"""
Model architectures for arrhythmia classification
"""
import tensorflow as tf
from keras.models import Sequential, Model
from keras.layers import (
    Input, Dense, LSTM, GRU, SimpleRNN, Bidirectional,
    Conv1D, MaxPooling1D, GlobalAveragePooling1D, GlobalMaxPooling1D,
    Dropout, BatchNormalization, Flatten, Add, LayerNormalization,
    MultiHeadAttention
)
from keras.optimizers import Adam

def build_simple_rnn(input_shape=(187, 1), num_classes=5):
    """Simple RNN baseline"""
    model = Sequential([
        Input(shape=input_shape),
        SimpleRNN(64, return_sequences=True),
        Dropout(0.3),
        SimpleRNN(32),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ], name='SimpleRNN')
    return model

def build_lstm(input_shape=(187, 1), num_classes=5):
    """LSTM baseline"""
    model = Sequential([
        Input(shape=input_shape),
        LSTM(128, return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ], name='LSTM')
    return model

def build_gru(input_shape=(187, 1), num_classes=5):
    """GRU baseline"""
    model = Sequential([
        Input(shape=input_shape),
        GRU(128, return_sequences=True),
        Dropout(0.3),
        GRU(64),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ], name='GRU')
    return model

def build_cnn(input_shape=(187, 1), num_classes=5):
    """CNN-only baseline"""
    model = Sequential([
        Input(shape=input_shape),
        
        Conv1D(64, kernel_size=5, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),
        
        Conv1D(128, kernel_size=5, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),
        
        Conv1D(256, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(num_classes, activation='softmax')
    ], name='CNN')
    return model

def build_transformer(input_shape=(187, 1), num_classes=5):
    """Transformer-only baseline"""
    inputs = Input(shape=input_shape)
    
    # Positional encoding via Conv1D
    x = Conv1D(128, kernel_size=1)(inputs)
    
    # Multi-head attention block
    attention_output = MultiHeadAttention(
        num_heads=4, 
        key_dim=128
    )(x, x)
    x = Add()([x, attention_output])
    x = LayerNormalization()(x)
    
    # Feed-forward network
    ff = Dense(256, activation='relu')(x)
    ff = Dropout(0.3)(ff)
    ff = Dense(128)(ff)
    x = Add()([x, ff])
    x = LayerNormalization()(x)
    
    # Second attention block
    attention_output2 = MultiHeadAttention(
        num_heads=4, 
        key_dim=128
    )(x, x)
    x = Add()([x, attention_output2])
    x = LayerNormalization()(x)
    
    # Classification head
    x = GlobalAveragePooling1D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.4)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs, name='Transformer')
    return model

def build_hybrid_cnn_bilstm_transformer(input_shape=(187, 1), num_classes=5):
    """
    Hybrid CNN-BiLSTM-Transformer architecture
    This is the main model that should outperform all baselines
    """
    inputs = Input(shape=input_shape)
    
    # ==================== CNN Feature Extractor ====================
    x = Conv1D(64, kernel_size=5, activation='relu', padding='same')(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)
    
    x = Conv1D(128, kernel_size=5, activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)
    
    x = Conv1D(256, kernel_size=3, activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    
    # ==================== Bidirectional LSTM ====================
    x = Bidirectional(LSTM(128, return_sequences=True))(x)
    x = Dropout(0.3)(x)
    
    # ==================== Multi-Head Attention (Transformer) ====================
    attention_output = MultiHeadAttention(
        num_heads=4, 
        key_dim=128,
        dropout=0.2
    )(x, x)
    
    x = Add()([x, attention_output])  # Residual connection
    x = LayerNormalization()(x)
    
    # ==================== Classification Head ====================
    x = GlobalAveragePooling1D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs, name='Hybrid_CNN_BiLSTM_Transformer')
    return model

def compile_model(model, learning_rate=0.001):
    """Compile model with optimizer and metrics"""
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def get_model(model_name, input_shape=(187, 1), num_classes=5):
    """Factory function to get any model by name"""
    models = {
        'simple_rnn': build_simple_rnn,
        'lstm': build_lstm,
        'gru': build_gru,
        'cnn': build_cnn,
        'transformer': build_transformer,
        'hybrid': build_hybrid_cnn_bilstm_transformer
    }
    
    if model_name.lower() not in models:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models.keys())}")
    
    model = models[model_name.lower()](input_shape, num_classes)
    return compile_model(model)

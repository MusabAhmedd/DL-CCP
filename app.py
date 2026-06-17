"""
app.py — Cardiac Arrhythmia Detection Web App
=============================================
Streamlit frontend: upload an ECG heartbeat (CSV row of 187 values) and the
trained Hybrid CNN-BiLSTM-Transformer model predicts one of 5 classes.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="ECG Arrhythmia Detector", page_icon="🫀", layout="centered")

CLASS_NAMES = {
    0: "N — Normal Beat",
    1: "S — Supraventricular Premature Beat",
    2: "V — Premature Ventricular Contraction (PVC)",
    3: "F — Fusion Beat",
    4: "Q — Unclassifiable / Paced",
}
DANGER = {2}  # PVC is the life-threatening class we flag

MODEL_CANDIDATES = [
    "models/saved_models/hybrid_final_model.h5",
    "models/saved_models/hybrid_final_model.keras",
    "hybrid_final_model.h5",
]


@st.cache_resource
def load_model():
    """Load the trained hybrid model (cached so it loads once)."""
    from keras.models import load_model as keras_load_model
    import sys
    sys.path.append('src')
    from models import get_model
    
    # First try loading saved model files
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            try:
                return keras_load_model(path, compile=False), path
            except Exception:
                pass
    
    # Fallback: build model architecture and load weights
    weights_path = "models/saved_models/hybrid_final_model.h5"
    if os.path.exists(weights_path):
        try:
            model = get_model('hybrid')
            model.load_weights(weights_path)
            return model, weights_path + " (built from weights)"
        except Exception:
            pass
    
    return None, None


@st.cache_resource
def load_scaler():
    """Load the saved StandardScaler from training, or fall back to fitting on raw data."""
    import joblib
    scaler_path = "models/saved_models/scaler.pkl"
    if os.path.exists(scaler_path):
        return joblib.load(scaler_path)
    # Fallback: fit on raw training data if available
    from sklearn.preprocessing import StandardScaler
    for path in ["data/raw/mitbih_train.csv", "mitbih_train.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path, header=None)
            sc = StandardScaler().fit(df.iloc[:, :-1].values)
            return sc
    return None


def preprocess(row, scaler):
    """row: 1D array of 187 values -> shaped (1, 187, 1) for the model."""
    x = np.asarray(row, dtype="float32")[:187]
    if x.shape[0] < 187:                      # pad short rows
        x = np.pad(x, (0, 187 - x.shape[0]))
    x = x.reshape(1, -1)
    if scaler is not None:
        x = scaler.transform(x)
    else:                                     # fallback: per-sample z-score
        x = (x - x.mean()) / (x.std() + 1e-9)
    return x.reshape(1, 187, 1)


def plot_ecg(signal):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=signal, mode="lines", line=dict(color="#c0392b", width=2)))
    fig.update_layout(title="ECG Heartbeat Waveform", xaxis_title="time-step",
                      yaxis_title="amplitude", height=320, margin=dict(l=10, r=10, t=40, b=10))
    return fig


# ---------------------------- UI ----------------------------
st.title("🫀 Cardiac Arrhythmia Detection")
st.caption("Hybrid CNN–BiLSTM–Transformer · MIT-BIH · 5-class ECG beat classification")

model, model_path = load_model()
scaler = load_scaler()

if model is None:
    st.warning(
        "No trained model found. Run the notebook / training scripts first so that "
        "`models/saved_models/hybrid_final_model.h5` exists, then reload this app."
    )
else:
    st.success(f"Model loaded: {model_path}")

st.markdown("Upload a CSV where each **row is one heartbeat** (187 ECG values, "
            "optionally a label in the last column), or try a sample below.")

uploaded = st.file_uploader("Upload ECG CSV", type=["csv"])
use_sample = st.button("Use a sample from data/raw/mitbih_test.csv")

data = None
if uploaded is not None:
    data = pd.read_csv(uploaded, header=None)
elif use_sample and os.path.exists("data/raw/mitbih_test.csv"):
    data = pd.read_csv("data/raw/mitbih_test.csv", header=None).sample(1, random_state=None)

if data is not None and model is not None:
    # take the first row; drop a trailing label column if 188 wide
    row = data.iloc[0].values
    if len(row) >= 188:
        row = row[:187]
    x = preprocess(row, scaler)
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))

    st.plotly_chart(plot_ecg(np.asarray(row[:187], dtype="float32")), use_container_width=True)

    label = CLASS_NAMES[pred]
    conf = float(probs[pred]) * 100
    if pred in DANGER:
        st.error(f"⚠️ **{label}** detected — confidence {conf:.1f}%")
        st.caption("PVC is a potentially life-threatening arrhythmia. This is a research "
                   "demo, not a medical device — always consult a clinician.")
    else:
        st.success(f"✅ **{label}** — confidence {conf:.1f}%")

    st.subheader("Class probabilities")
    prob_df = pd.DataFrame({"Class": list(CLASS_NAMES.values()),
                            "Probability (%)": (probs * 100).round(2)})
    st.bar_chart(prob_df.set_index("Class"))

st.markdown("---")
st.caption("Deep Learning CCP · sequence-classification with RNN + Transformer components.")

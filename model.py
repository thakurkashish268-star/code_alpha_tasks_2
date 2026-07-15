"""
=============================================================
  TASK 2: EMOTION RECOGNITION FROM SPEECH
  Author: [Your Name]
  Dataset: RAVDESS-style synthetic audio features
  Goal: Classify speech audio into 7 emotions
  Models: SVM, CNN, LSTM
=============================================================

  To use REAL RAVDESS dataset:
  1. Download from: https://zenodo.org/record/1188976
  2. Replace generate_ravdess_features() with extract_features_from_file()
  3. Re-run — everything else stays the same
=============================================================
"""

# ── Imports ────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings, os
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, Conv1D, MaxPooling1D,
    LSTM, Flatten, BatchNormalization
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ── Constants ──────────────────────────────────────────────────
EMOTIONS = {1:'neutral', 2:'calm', 3:'happy', 4:'sad', 5:'angry', 6:'fearful', 7:'disgust'}
EMOTION_LABELS = list(EMOTIONS.values())
N_EMOTIONS = len(EMOTIONS)
N_FEATURES = 180   # 40 MFCC means + 40 MFCC stds + 12 Chroma + 88 Mel bands

# ── 1. Feature Extraction (Real Files) ─────────────────────────
def extract_features_from_file(file_path):
    """
    Extract MFCCs, Chroma, and Mel Spectrogram from a real .wav file.
    USE THIS function when working with real RAVDESS audio files.

    Args:
        file_path (str): Path to a .wav audio file

    Returns:
        np.ndarray: Feature vector of shape (180,)
    """
    import librosa
    y, sr = librosa.load(file_path, duration=3, offset=0.5)

    mfcc      = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc.T, axis=0)   # Shape (40,)
    mfcc_std  = np.std(mfcc.T,  axis=0)   # Shape (40,)

    chroma      = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma.T, axis=0)  # Shape (12,)

    mel      = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_mean = np.mean(mel.T, axis=0)[:88]   # Shape (88,)

    return np.concatenate([mfcc_mean, mfcc_std, chroma_mean, mel_mean])  # (180,)

# ── 2. Synthetic Data Generation ───────────────────────────────
def generate_ravdess_features(n_samples=1400, n_features=N_FEATURES, random_state=42):
    """
    Simulate RAVDESS-style features for 7 emotions.
    Replace with extract_features_from_file() for real data.
    """
    np.random.seed(random_state)
    X, y = [], []

    emotion_profiles = {
        'neutral': {'energy': 0.0,  'pitch': 0.0,  'tempo': 0.0 },
        'calm':    {'energy':-0.5,  'pitch':-0.3,  'tempo':-0.4 },
        'happy':   {'energy': 0.8,  'pitch': 0.7,  'tempo': 0.6 },
        'sad':     {'energy':-0.7,  'pitch':-0.6,  'tempo':-0.5 },
        'angry':   {'energy': 1.2,  'pitch': 0.5,  'tempo': 0.8 },
        'fearful': {'energy': 0.3,  'pitch': 0.9,  'tempo': 0.4 },
        'disgust': {'energy': 0.2,  'pitch':-0.2,  'tempo': 0.1 },
    }

    samples_per_emotion = n_samples // N_EMOTIONS
    for emotion_id, emotion_name in EMOTIONS.items():
        profile = emotion_profiles[emotion_name]
        for _ in range(samples_per_emotion):
            features = np.random.randn(n_features)
            features[:40]   += profile['energy'] * 0.8
            features[40:80] += profile['pitch']  * 0.6
            features[80:120]+= profile['tempo']  * 0.5
            features        += np.random.randn(n_features) * 0.3
            X.append(features)
            y.append(emotion_name)

    return np.array(X), np.array(y)

# ── 3. Preprocess ───────────────────────────────────────────────
def preprocess(X, y_raw):
    """Encode labels, split, scale, and reshape for all model types."""
    le       = LabelEncoder()
    y_enc    = le.fit_transform(y_raw)
    y_cat    = to_categorical(y_enc)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
    _,    _,    y_tr_c, y_te_c = train_test_split(X, y_cat, test_size=0.2, random_state=42, stratify=y_enc)

    scaler    = StandardScaler()
    X_tr_s    = scaler.fit_transform(X_tr)
    X_te_s    = scaler.transform(X_te)

    X_tr_3d   = X_tr_s.reshape(X_tr_s.shape[0], X_tr_s.shape[1], 1)
    X_te_3d   = X_te_s.reshape(X_te_s.shape[0], X_te_s.shape[1], 1)

    return X_tr_s, X_te_s, X_tr_3d, X_te_3d, y_tr, y_te, y_tr_c, y_te_c, le

# ── 4. Build CNN ────────────────────────────────────────────────
def build_cnn(input_shape, n_classes):
    """
    1D CNN for audio feature classification.
    Treats MFCC vector as a 1D signal and scans it with filters.
    """
    model = Sequential([
        Conv1D(64, kernel_size=5, activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        Conv1D(128, kernel_size=5, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.4),
        Dense(n_classes, activation='softmax')
    ], name='EmotionCNN')

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ── 5. Build LSTM ───────────────────────────────────────────────
def build_lstm(input_shape, n_classes):
    """
    LSTM for sequential pattern recognition in audio features.
    Processes MFCC vector time-step by time-step.
    """
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.3),
        LSTM(64,  return_sequences=False),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(n_classes, activation='softmax')
    ], name='EmotionLSTM')

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ── 6. Visualise ────────────────────────────────────────────────
def visualise(results, cnn_history, lstm_history, y_test, best_preds, le, X, y_raw, output_dir="."):
    """Generate 6-panel evaluation dashboard."""
    os.makedirs(output_dir, exist_ok=True)
    palette = ['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860','#DA8BC3']
    sns.set_style("darkgrid")

    fig = plt.figure(figsize=(22, 18))
    fig.suptitle("Emotion Recognition from Speech — Dashboard", fontsize=17, fontweight='bold')
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    # Panel 1: Accuracy bars
    ax1 = fig.add_subplot(gs[0, 0])
    names = list(results.keys())
    accs  = [results[n] for n in names]
    ax1.bar(names, accs, color=['#4C72B0','#DD8452','#55A868'], edgecolor='black', width=0.5)
    ax1.set_ylim(0, 1.1); ax1.set_title("Model Accuracy", fontweight='bold')
    for i, (n, a) in enumerate(zip(names, accs)):
        ax1.text(i, a+0.02, f'{a:.3f}', ha='center', fontweight='bold')

    # Panel 2: CNN training curve
    ax2 = fig.add_subplot(gs[0, 1])
    ep  = range(1, len(cnn_history.history['accuracy'])+1)
    ax2.plot(ep, cnn_history.history['accuracy'],     label='Train', color='#4C72B0', lw=2)
    ax2.plot(ep, cnn_history.history['val_accuracy'], label='Val',   color='#DD8452', lw=2, linestyle='--')
    ax2.set_title("CNN Training Curve", fontweight='bold')
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend(); ax2.set_ylim(0,1)

    # Panel 3: LSTM training curve
    ax3 = fig.add_subplot(gs[0, 2])
    ep2 = range(1, len(lstm_history.history['accuracy'])+1)
    ax3.plot(ep2, lstm_history.history['accuracy'],     label='Train', color='#55A868', lw=2)
    ax3.plot(ep2, lstm_history.history['val_accuracy'], label='Val',   color='#C44E52', lw=2, linestyle='--')
    ax3.set_title("LSTM Training Curve", fontweight='bold')
    ax3.set_xlabel("Epoch"); ax3.set_ylabel("Accuracy"); ax3.legend(); ax3.set_ylim(0,1)

    # Panel 4: Confusion matrix
    ax4 = fig.add_subplot(gs[1, :2])
    cm  = confusion_matrix(y_test, best_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.0%', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_,
                ax=ax4, linewidths=0.5)
    ax4.set_title("Confusion Matrix (Best Model)", fontweight='bold')
    ax4.set_xlabel("Predicted"); ax4.set_ylabel("Actual")
    ax4.tick_params(axis='x', rotation=30)

    # Panel 5: F1 per emotion
    from sklearn.metrics import f1_score
    ax5 = fig.add_subplot(gs[1, 2])
    f1s = f1_score(y_test, best_preds, average=None, zero_division=0)
    colors_f1 = ['#55A868' if f>=0.7 else '#DD8452' if f>=0.5 else '#C44E52' for f in f1s]
    ax5.barh(le.classes_, f1s, color=colors_f1, edgecolor='black')
    ax5.set_xlim(0, 1.1); ax5.set_title("Per-Emotion F1-Score", fontweight='bold')
    ax5.set_xlabel("F1-Score")

    # Panel 6: MFCC pattern per emotion
    ax6 = fig.add_subplot(gs[2, :2])
    for emotion in EMOTION_LABELS:
        mask = y_raw == emotion
        ax6.plot(X[mask, :40].mean(axis=0), label=emotion, alpha=0.85, lw=1.8)
    ax6.set_title("Mean MFCC Pattern per Emotion", fontweight='bold')
    ax6.set_xlabel("MFCC Coefficient"); ax6.set_ylabel("Mean Value")
    ax6.legend(loc='upper right', fontsize=8, ncol=2)
    ax6.axhline(0, color='black', linestyle='--', alpha=0.3)

    # Panel 7: Distribution
    ax7 = fig.add_subplot(gs[2, 2])
    counts = pd.Series(y_raw).value_counts()
    ax7.pie(counts.values, labels=counts.index, autopct='%1.0f%%', colors=palette, startangle=90)
    ax7.set_title("Emotion Distribution", fontweight='bold')

    out_path = os.path.join(output_dir, "emotion_dashboard.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"  Dashboard saved → {out_path}")
    plt.close()

# ── Main ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  EMOTION RECOGNITION FROM SPEECH")
    print("=" * 55)

    print("\n[1/5] Generating RAVDESS-style features...")
    X, y_raw = generate_ravdess_features()
    print(f"  Shape: {X.shape} | Classes: {np.unique(y_raw)}")

    print("\n[2/5] Preprocessing...")
    X_tr_s, X_te_s, X_tr_3d, X_te_3d, y_tr, y_te, y_tr_c, y_te_c, le = preprocess(X, y_raw)

    print("\n[3/5] Training SVM...")
    svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
    svm.fit(X_tr_s, y_tr)
    acc_svm = accuracy_score(y_te, svm.predict(X_te_s))
    print(f"  SVM Accuracy: {acc_svm:.3f}")

    print("\n[4/5] Training CNN + LSTM...")
    es = EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, verbose=0)

    cnn = build_cnn((X_tr_3d.shape[1], 1), N_EMOTIONS)
    cnn_hist = cnn.fit(X_tr_3d, y_tr_c, epochs=40, batch_size=32,
                       validation_split=0.15, callbacks=[es], verbose=0)
    acc_cnn = accuracy_score(y_te, np.argmax(cnn.predict(X_te_3d, verbose=0), axis=1))

    lstm = build_lstm((X_tr_3d.shape[1], 1), N_EMOTIONS)
    lstm_hist = lstm.fit(X_tr_3d, y_tr_c, epochs=40, batch_size=32,
                         validation_split=0.15, callbacks=[es], verbose=0)
    acc_lstm = accuracy_score(y_te, np.argmax(lstm.predict(X_te_3d, verbose=0), axis=1))

    print(f"  CNN Accuracy:  {acc_cnn:.3f}")
    print(f"  LSTM Accuracy: {acc_lstm:.3f}")

    print("\n[5/5] Evaluating and saving...")
    results = {"SVM": acc_svm, "CNN": acc_cnn, "LSTM": acc_lstm}
    best_name  = max(results, key=results.get)
    best_preds = {
        "SVM":  svm.predict(X_te_s),
        "CNN":  np.argmax(cnn.predict(X_te_3d, verbose=0), axis=1),
        "LSTM": np.argmax(lstm.predict(X_te_3d, verbose=0), axis=1),
    }[best_name]

    print(f"\n── Results ──────────────────────────────────────")
    for k, v in results.items():
        print(f"  {k:<6}: {v:.3f}")
    print(f"\n  Best Model: {best_name} ({results[best_name]:.3f})")

    print(f"\n── Classification Report ({best_name}) ──────────")
    print(classification_report(y_te, best_preds, target_names=le.classes_, zero_division=0))

    visualise(results, cnn_hist, lstm_hist, y_te, best_preds, le, X, y_raw, output_dir="outputs")
    print("\n✅ Done!")

import os
import numpy as np
import wfdb
import pywt
from scipy.signal import butter, filtfilt, iirnotch, find_peaks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import tensorflow as tf
import seaborn as sns
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings("ignore")

# ---------------------- SETTINGS ----------------------
MITBIH_PATH = r"C:\Users\LENOVO\OneDrive\Desktop\ECG project\mit-bih-arrhythmia-database-1.0.0"
RECORDS = [
    '100','101','102','103','104','105','106','107','108','109',
    '111','112','113','114','115','116','117','118','119',
    '121','122','123','124','200','201','202','203','205','207','208','209',
    '210','212','213','214','215','217','219','220','221','222','223',
    '228','230','231','232','233','234'
]

SAMPLE_RATE = 360
WINDOW_LEN = 250
HALF_WIN = WINDOW_LEN // 2

EPOCHS_GAN = 1000
EPOCHS_MODEL = 200

LABEL_MAP = {'N':0, 'A':1, 'V':2, 'F':3, 'f':4}
CLASS_NAMES = ['Normal','AF','PVC','FVN','FPN']

# ---------------------- FILTERS ----------------------
def bandpass_filter(sig, fs, lowcut=0.5, highcut=40.0, order=3):
    nyq = 0.5 * fs
    low, high = lowcut/nyq, highcut/nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, sig)

def notch_filter(sig, fs, freq=50.0, quality=30.0):
    b, a = iirnotch(freq/(fs/2), quality)
    return filtfilt(b, a, sig)

def remove_baseline(sig, fs, cutoff=0.5):
    nyq = 0.5 * fs
    b, a = butter(1, cutoff/nyq, btype='high')
    return filtfilt(b, a, sig)

def preprocess_signal(sig, fs=SAMPLE_RATE):
    s = sig.copy()
    s = remove_baseline(s, fs)
    s = bandpass_filter(s, fs)
    s = notch_filter(s, fs)
    return s

# ---------------------- LOAD MIT-BIH DATA ----------------------
def load_mit_records(path, records):
    beats, labels = [], []
    for rec in records:
        rec_path = os.path.join(path, rec)
        print(f"Loading record {rec} ...")
        record = wfdb.rdsamp(rec_path)
        sig = record[0][:, 0] if isinstance(record, tuple) else record.p_signal[:, 0]
        ann = wfdb.rdann(rec_path, 'atr')
        sig = preprocess_signal(sig)
        for samp, sym in zip(ann.sample, ann.symbol):
            if sym in LABEL_MAP:
                if samp - HALF_WIN < 0 or samp + HALF_WIN >= len(sig):
                    continue
                beat = sig[samp - HALF_WIN : samp + HALF_WIN]
                beats.append(beat)
                labels.append(LABEL_MAP[sym])
    return np.array(beats), np.array(labels)

# ---------------------- GAN SECTION ----------------------
def build_generator(input_dim=100, out_len=WINDOW_LEN):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(256, activation='relu')(inp)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dense(out_len, activation='tanh')(x)
    return models.Model(inp, x, name='generator')

def build_discriminator(in_len=WINDOW_LEN):
    inp = layers.Input(shape=(in_len,1))
    x = layers.Conv1D(32, 7, strides=2, padding='same', activation='relu')(inp)
    x = layers.Conv1D(64, 5, strides=2, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inp, x, name='discriminator')

def train_gan(beats, epochs=EPOCHS_GAN, batch_size=64, z_dim=100):
    n = beats.shape[0]
    if n < 10:
        print("Too few beats for GAN; skipping.")
        return None

    gen = build_generator(z_dim, beats.shape[1])
    disc = build_discriminator(beats.shape[1])
    disc.compile(optimizer='adam', loss='binary_crossentropy')
    disc.trainable = False

    z = layers.Input(shape=(z_dim,))
    fake = gen(z)
    fake_exp = layers.Reshape((beats.shape[1],1))(fake)
    validity = disc(fake_exp)
    combined = models.Model(z, validity)
    combined.compile(optimizer='adam', loss='binary_crossentropy')

    real = beats.reshape((-1, beats.shape[1],1))
    real = (real - real.mean()) / (real.std() + 1e-8)
    half = batch_size // 2

    for e in range(epochs):
        idx = np.random.randint(0, n, half)
        real_beats = real[idx]
        z_noise = np.random.normal(0,1,(half, z_dim))
        fake_beats = gen.predict(z_noise)
        fake_beats = fake_beats.reshape((-1, beats.shape[1],1))

        d_loss_real = disc.train_on_batch(real_beats, np.ones((half,1)))
        d_loss_fake = disc.train_on_batch(fake_beats, np.zeros((half,1)))
        d_loss = 0.5 * (d_loss_real + d_loss_fake)

        z_noise = np.random.normal(0,1,(batch_size, z_dim))
        g_loss = combined.train_on_batch(z_noise, np.ones((batch_size,1)))

        if (e+1) % max(1, epochs//5) == 0:
            print(f"GAN epoch {e+1}/{epochs}  d_loss={d_loss:.4f}  g_loss={g_loss:.4f}")
    return gen

# ---------------------- CNN–BiLSTM–Attention ----------------------
def attention_block(inputs):
    time_steps = K.int_shape(inputs)[1]
    a = layers.Permute((2,1))(inputs)
    a = layers.Dense(time_steps, activation='softmax')(a)
    a_probs = layers.Permute((2,1))(a)
    output = layers.multiply([inputs, a_probs])
    return layers.Lambda(lambda x: K.sum(x, axis=1))(output)

def build_classifier(input_length=WINDOW_LEN, n_classes=5):
    inp = layers.Input(shape=(input_length,1))
    x = layers.Conv1D(32, 7, activation='relu', padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 5, activation='relu', padding='same')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = attention_block(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    model = models.Model(inp, out)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ---------------------- MAIN PIPELINE ----------------------
def main_pipeline():
    beats, labels = load_mit_records(MITBIH_PATH, RECORDS)
    print("Loaded:", beats.shape, np.unique(labels, return_counts=True))

    print("\n--- Plotting raw and processed ECG stages ---")

    # 1️⃣ Raw ECG
    example_record = os.path.join(MITBIH_PATH, RECORDS[0])
    raw_record = wfdb.rdsamp(example_record)
    raw_sig = raw_record[0][:, 0] if isinstance(raw_record, tuple) else raw_record.p_signal[:, 0]
    plt.figure(figsize=(10,3))
    plt.plot(raw_sig[:1500], color='red')
    plt.title("1Raw ECG Signal")
    plt.xlabel("Samples"); plt.ylabel("Amplitude (mV)"); plt.tight_layout(); plt.show()

    # 2️⃣ After preprocessing
    processed_sig = preprocess_signal(raw_sig)
    plt.figure(figsize=(10,3))
    plt.plot(processed_sig[:1500], color='teal')
    plt.title("2After Preprocessing (Bandpass + Notch + Baseline Removal)")
    plt.xlabel("Samples"); plt.ylabel("Amplitude (mV)"); plt.tight_layout(); plt.show()

    # 3️⃣ GAN generated vs real
    try:
        unique_classes, counts = np.unique(labels, return_counts=True)
        smallest_class = unique_classes[np.argmin(counts)]
        minority_beats = beats[labels == smallest_class]
        gan_gen = train_gan(minority_beats, epochs=30)
        if gan_gen:
            z_noise = np.random.normal(0, 1, (3, 100))
            fake_beats = gan_gen.predict(z_noise)
            plt.figure(figsize=(10,3))
            plt.plot(fake_beats[0], label='GAN Generated', color='magenta')
            plt.plot(minority_beats[0], label='Real Beat', color='black', alpha=0.7)
            plt.legend(); plt.title("GAN Generated vs Real ECG Beat")
            plt.xlabel("Samples"); plt.ylabel("Amplitude (normalized)")
            plt.tight_layout(); plt.show()
    except Exception as e:
        print(f"GAN plotting skipped: {e}")

    # Feature extraction (Separate Plots)
    test_sig = processed_sig[:1500]
    peaks, _ = find_peaks(test_sig, distance=80, height=np.mean(test_sig)+0.1)
    rr_intervals = np.diff(peaks) / SAMPLE_RATE
    qrs_widths = [(min(len(test_sig)-1,p+15)-max(0,p-15))/SAMPLE_RATE for p in peaks]

    plt.figure(figsize=(10,3))
    plt.plot(test_sig, color='darkblue'); plt.plot(peaks, test_sig[peaks],'ro', label='R-peaks')
    plt.legend(); plt.title("(a) R-Peaks Detection")
    plt.xlabel("Samples"); plt.ylabel("Amplitude (mV)"); plt.tight_layout(); plt.show()

    plt.figure(figsize=(8,3))
    plt.plot(rr_intervals, marker='o', color='teal')
    plt.title("(b) R–R Intervals")
    plt.xlabel("Beat Index"); plt.ylabel("R–R Interval (s)")
    plt.grid(True); plt.tight_layout(); plt.show()

    plt.figure(figsize=(8,3))
    plt.plot(qrs_widths, marker='s', color='purple')
    plt.title("(c) QRS Width per Beat")
    plt.xlabel("Beat Index"); plt.ylabel("Width (s)")
    plt.grid(True); plt.tight_layout(); plt.show()

    print(f"Mean RR Interval: {np.mean(rr_intervals):.3f}s | Mean QRS Width: {np.mean(qrs_widths):.3f}s")

    # After DWT Transform
    coeffs = pywt.wavedec(test_sig, 'db4', level=4)
    reconstructed = pywt.waverec(coeffs, 'db4')[:1500]
    plt.figure(figsize=(10,3))
    plt.plot(test_sig, label='Preprocessed ECG', color='green')
    plt.plot(reconstructed, label='After DWT Reconstruction', color='red')
    plt.legend(); plt.title("After DWT Transform — Smoothed ECG")
    plt.xlabel("Samples"); plt.ylabel("Amplitude (mV)")
    plt.tight_layout(); plt.show()
    
    # Apply DWT reconstruction
    coeffs = pywt.wavedec(processed_sig, 'db4', level=4)  # Use processed_sig instead of test_sig
    dwt_reconstructed = pywt.waverec(coeffs, 'db4')[:1500]

    plt.figure(figsize=(15, 6))

    # Plot with adjusted parameters for better visibility
    plt.plot(raw_sig[:1500], label='Raw ECG', color='gray', linewidth=2, alpha=0.8)
    plt.plot(processed_sig[:1500], label='Preprocessed ECG', color='teal', linewidth=2.5)
    plt.plot(dwt_reconstructed, label='After DWT Reconstruction', color='red', linewidth=2, linestyle='--')

    plt.title("Comparison: Raw ECG vs Preprocessed ECG vs DWT")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude (mV)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()
    
    # ----------- Split Data -----------
    beats = (beats - beats.mean(axis=1, keepdims=True)) / (beats.std(axis=1, keepdims=True) + 1e-8)
    X = beats[..., np.newaxis]
    y = to_categorical(labels, num_classes=len(CLASS_NAMES))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=labels, random_state=42
    )

    # ----------- Apply DWT to Split Data -----------
    def apply_dwt(data):
        dwt_data = []
        for i in range(data.shape[0]):
            coeffs = pywt.wavedec(data[i, :, 0], 'db4', level=3)
            reconstructed = pywt.waverec(coeffs, 'db4')
            reconstructed = reconstructed[:WINDOW_LEN]
            dwt_data.append(reconstructed)
        return np.array(dwt_data)[..., np.newaxis]

    print("Applying DWT to train/test sets...")
    X_train = apply_dwt(X_train)
    X_test = apply_dwt(X_test)

    model = build_classifier(WINDOW_LEN, len(CLASS_NAMES))
    model.summary()
    history = model.fit(X_train, y_train, validation_split=0.1, epochs=EPOCHS_MODEL, batch_size=64)

    # Generate predictions for both training and testing sets
    print("Generating training predictions...")
    y_train_pred = model.predict(X_train, verbose=1)
    y_train_pred_classes = np.argmax(y_train_pred, axis=1)
    y_train_true_classes = np.argmax(y_train, axis=1)

    print("Generating testing predictions...")
    y_test_pred = model.predict(X_test, verbose=1)
    y_test_pred_classes = np.argmax(y_test_pred, axis=1)
    y_test_true_classes = np.argmax(y_test, axis=1)



    # ---------- CONFUSION MATRICES FOR BOTH TRAINING AND TESTING ----------
    # Create subplots for both confusion matrices
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Training Confusion Matrix
    cm_train = confusion_matrix(y_train_true_classes, y_train_pred_classes)
    sns.heatmap(cm_train, annot=True, fmt='d', cmap='Greens', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={'label': 'Number of Samples'}, ax=ax1)
    ax1.set_title("Training Confusion Matrix\nCNN BiLSTM Attention Model", 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel("Predicted Class", fontweight='bold')
    ax1.set_ylabel("True Class", fontweight='bold')

    # Testing Confusion Matrix
    cm_test = confusion_matrix(y_test_true_classes, y_test_pred_classes)
    sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={'label': 'Number of Samples'}, ax=ax2)
    ax2.set_title("Testing Confusion Matrix\nCNN BiLSTM Attention Model", 
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel("Predicted Class", fontweight='bold')
    ax2.set_ylabel("True Class", fontweight='bold')

    plt.tight_layout()
    plt.show()

    from sklearn.metrics import matthews_corrcoef, multilabel_confusion_matrix
    import pandas as pd

    def compute_extra_metrics_table(y_true, y_pred, class_names):
        """
        Returns a pandas DataFrame containing:
        Accuracy, Precision, Recall, F1, Specificity, FPR, FNR, NPV, MCC for each class.
        """
        mcm = multilabel_confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
        rows = []
        for i, cname in enumerate(class_names):
            tn, fp, fn, tp = mcm[i].ravel()
            acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            specificity = tn / (tn + fp + 1e-8)
            fpr = fp / (fp + tn + 1e-8)
            fnr = fn / (fn + tp + 1e-8)
            npv = tn / (tn + fn + 1e-8)
            mcc = matthews_corrcoef((y_true == i).astype(int), (y_pred == i).astype(int))
            rows.append([
                cname, acc, precision, recall, f1, specificity, fpr, fnr, npv, mcc
            ])
        df = pd.DataFrame(rows, columns=[
            "Class", "Accuracy", "Precision", "Recall", "F1-Score",
            "Specificity", "FPR", "FNR", "NPV", "MCC"
        ])
        return df

    print("\nAdditional Metrics (per class) - TEST SET (detailed table):\n")
    df_metrics = compute_extra_metrics_table(y_test_true, y_test_pred, CLASS_NAMES)


    from tabulate import tabulate

    # Round all values in the df_metrics to 5 decimals
    df_rounded = df_metrics.round(5)

    print("\n----- 9 PARAMETERS METRICS TABLE (TABULATE VIEW, 5 DIGITS) -----\n")

    table = tabulate(
        df_rounded.values,
        headers=df_rounded.columns,
        tablefmt="pretty",
        floatfmt=".5f"
    )

    print(table)

    # Print detailed metrics for both sets
    print("\n" + "="*60)
    print("TRAINING SET METRICS")
    print("="*60)
    print(classification_report(y_train_true_classes, y_train_pred_classes, 
                              target_names=CLASS_NAMES))

    print("\n" + "="*60)
    print("TESTING SET METRICS")
    print("="*60)
    print(classification_report(y_test_true_classes, y_test_pred_classes, 
                              target_names=CLASS_NAMES))

    # Calculate and print accuracies
    train_accuracy = np.mean(y_train_true_classes == y_train_pred_classes)
    test_accuracy = np.mean(y_test_true_classes == y_test_pred_classes)

    print(f"\nTraining Accuracy: {train_accuracy:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.4f}")

    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()

# ----------------------
if __name__== "__main__":
    main_pipeline()
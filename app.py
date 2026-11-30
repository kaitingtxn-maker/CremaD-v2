import os
import glob
import zipfile
import tempfile
import urllib.request
import streamlit as st
import librosa
import librosa.display
import soundfile as sf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

st.set_page_config(
    page_title="CREMA-D Audio Emotion Recognition Dashboard",
    page_icon="🎙️",
    layout="wide"
)

st.title("CREMA-D Speech Emotion Recognition (SER) Dashboard")

RELEASE_ZIP_URL = "https://github.com/kaitingtxn-maker/CremaD-v2/releases/download/zip/AudioWAV.zip"

with st.expander("📌 Dashboard Summary & Pipeline Architecture", expanded=True):
    st.markdown("""
    * **Cloud Dataset Ingestion:** Automatically downloads, extracts, and caches the full CREMA-D `.zip` archive from GitHub Releases.
    * **Exploratory Data Analysis (EDA):** Visualizes emotion class distribution, intensity breakdown, actor coverage, duration boxplots, and audio metadata summaries.
    * **Signal & Acoustic Feature Extraction:** Extracts **MFCCs (Mean & Std)**, **Chroma STFT**, **Mel-Spectrogram**, **Zero Crossing Rate (ZCR)**, and **RMS Energy** via `librosa`.
    * **Modeling & Classification:** Trains and evaluates multiple classifiers (**Random Forest, SVM, XGBoost, KNN, MLP Neural Network**) with configurable train-test split, feature scaling, and hyperparameter tuning.
    * **Model Evaluation & Live Inference:** Displays Accuracy, Precision, Recall, F1-Score, Confusion Matrix heatmaps, and real-time emotion prediction with confidence probabilities on any dataset sample or uploaded `.wav` file.
    """)

EMOTION_MAPPING = {
    "ANG": "Anger",
    "DIS": "Disgust",
    "FEA": "Fear",
    "HAP": "Happy",
    "NEU": "Neutral",
    "SAD": "Sad"
}

INTENSITY_MAPPING = {
    "LO": "Low",
    "MD": "Medium",
    "HI": "High",
    "XX": "Unspecified"
}

def parse_cremad_filename(filename, full_path):
    parts = filename.replace(".wav", "").split("_")
    if len(parts) == 4 and parts[2] in EMOTION_MAPPING:
        return {
            "filename": filename,
            "path": full_path,
            "actor_id": parts[0],
            "sentence": parts[1],
            "emotion_code": parts[2],
            "emotion": EMOTION_MAPPING[parts[2]],
            "intensity_code": parts[3],
            "intensity": INTENSITY_MAPPING.get(parts[3], parts[3])
        }
    return None

def scan_directory(dataset_dir):
    audio_files = glob.glob(os.path.join(dataset_dir, "**", "*.wav"), recursive=True)
    data = []
    lfs_pointer_count = 0

    for file in audio_files:
        if os.path.getsize(file) < 1024:
            lfs_pointer_count += 1
            continue
        filename = os.path.basename(file)
        parsed = parse_cremad_filename(filename, file)
        if parsed:
            data.append(parsed)

    if lfs_pointer_count > 0 and not data:
        st.error(
            f"⚠️ Found {lfs_pointer_count} `.wav` files, but they are tiny (~130-byte) Git LFS pointers instead of real audio."
        )
    return pd.DataFrame(data)

def ensure_release_dataset(url):
    cache_root = os.path.join(tempfile.gettempdir(), f"cremad_release_{abs(hash(url))}")
    zip_path = os.path.join(cache_root, "AudioWAV.zip")
    extract_dir = os.path.join(cache_root, "extracted")
    marker_file = os.path.join(extract_dir, ".done")

    os.makedirs(cache_root, exist_ok=True)

    if not os.path.exists(zip_path) or os.path.getsize(zip_path) < 1024:
        urllib.request.urlretrieve(url, zip_path)

    if not os.path.exists(marker_file):
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith(".wav") and not os.path.basename(member).startswith("._"):
                    zf.extract(member, extract_dir)
        with open(marker_file, "w") as f:
            f.write("ok")

    return scan_directory(extract_dir)

@st.cache_data
def extract_audio_properties(df):
    durations, sample_rates, channels = [], [], []
    for file in df["path"]:
        try:
            info = sf.info(file)
            durations.append(info.duration)
            sample_rates.append(info.samplerate)
            channels.append(info.channels)
        except Exception:
            durations.append(np.nan)
            sample_rates.append(np.nan)
            channels.append(np.nan)
    df_copy = df.copy()
    df_copy["duration"] = durations
    df_copy["sample_rate"] = sample_rates
    df_copy["channels"] = channels
    return df_copy

def extract_single_audio_features(audio_source, n_mfcc=20, use_mfcc=True, use_chroma=True, use_mel=True, use_zcr=True, use_rms=True):
    if hasattr(audio_source, "seek"):
        audio_source.seek(0)
    y, sr = librosa.load(audio_source, sr=16000, mono=True)
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) == 0:
        y = np.zeros(16000)

    features = []
    if use_mfcc:
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        features.extend(np.mean(mfcc, axis=1))
        features.extend(np.std(mfcc, axis=1))
    if use_chroma:
        stft = np.abs(librosa.stft(y))
        chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
        features.extend(np.mean(chroma, axis=1))
    if use_mel:
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=32)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        features.extend(np.mean(mel_db, axis=1))
    if use_zcr:
        zcr = librosa.feature.zero_crossing_rate(y=y)
        features.append(np.mean(zcr))
        features.append(np.std(zcr))
    if use_rms:
        rms = librosa.feature.rms(y=y)
        features.append(np.mean(rms))
        features.append(np.std(rms))

    return np.array(features, dtype=np.float32)

def extract_dataset_features(df_subset, n_mfcc, use_mfcc, use_chroma, use_mel, use_zcr, use_rms):
    X_list = []
    y_list = []
    first_error = None

    progress_bar = st.progress(0, text="Extracting acoustic features...")
    total = len(df_subset)

    for idx, (_, row) in enumerate(df_subset.iterrows()):
        try:
            feat = extract_single_audio_features(
                row["path"], n_mfcc, use_mfcc, use_chroma, use_mel, use_zcr, use_rms
            )
            X_list.append(feat)
            y_list.append(row["emotion"])
        except Exception as e:
            if first_error is None:
                first_error = f"{type(e).__name__}: {e}"
        if (idx + 1) % 25 == 0 or (idx + 1) == total:
            progress_bar.progress((idx + 1) / total, text=f"Extracting acoustic features: {idx + 1}/{total} files")

    progress_bar.empty()
    return np.array(X_list), np.array(y_list), first_error

# --- Auto-Load Dataset from GitHub Release ---
df = pd.DataFrame()
st.sidebar.header("📂 Dataset Status")

try:
    with st.spinner("Downloading & extracting CREMA-D dataset from GitHub Release..."):
        df = ensure_release_dataset(RELEASE_ZIP_URL)
    if not df.empty:
        st.sidebar.success(f"Loaded {len(df):,} audio files.")
    else:
        st.sidebar.error("Archive downloaded, but no valid `.wav` files were found.")
except Exception as e:
    st.sidebar.error(f"Failed to download dataset: {e}")

st.sidebar.divider()
st.sidebar.subheader("🧪 Custom Audio Input")
uploaded_file = st.sidebar.file_uploader("Upload a .wav file to inspect & classify:", type=["wav"])

# --- Main Dashboard ---
if not df.empty:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Audio Files", f"{len(df):,}")
    col2.metric("Unique Actors", df["actor_id"].nunique())
    col3.metric("Emotion Classes", df["emotion"].nunique())
    col4.metric("Intensity Levels", df["intensity"].nunique())

    st.divider()

    tab_eda, tab_signal, tab_scheme, tab_train, tab_predict = st.tabs([
        "📊 1. Exploratory Data Analysis (EDA)",
        "🔊 2. Audio Signal & Spectral Inspection",
        "🗺️ 3. Modeling Scheme & Pipeline",
        "🤖 4. Model Training & Evaluation",
        "🎯 5. Live Emotion Prediction"
    ])

    # =========================================================================
    # TAB 1: EXPLORATORY DATA ANALYSIS (EDA)
    # =========================================================================
    with tab_eda:
        st.subheader("Dataset Metadata & Acoustic Distribution")
        st.dataframe(df[["filename", "actor_id", "sentence", "emotion", "intensity"]].head(15), use_container_width=True)

        with st.spinner("Computing audio durations, sample rates, and channels..."):
            df_stats = extract_audio_properties(df)

        st.markdown("**Audio Properties Summary Statistics**")
        st.dataframe(df_stats[["duration", "sample_rate", "channels"]].describe(), use_container_width=True)

        eda_col1, eda_col2 = st.columns(2)
        with eda_col1:
            fig1, ax1 = plt.subplots(figsize=(7, 4))
            sns.countplot(
                data=df_stats,
                x="emotion",
                hue="emotion",
                order=df_stats["emotion"].value_counts().index,
                ax=ax1,
                palette="viridis",
                legend=False
            )
            ax1.set_title("Class Distribution by Emotion Category")
            ax1.set_xlabel("Emotion")
            ax1.set_ylabel("Audio Count")
            plt.xticks(rotation=30)
            st.pyplot(fig1)

        with eda_col2:
            fig2, ax2 = plt.subplots(figsize=(7, 4))
            sns.boxplot(
                data=df_stats.dropna(subset=["duration"]),
                x="emotion",
                y="duration",
                hue="emotion",
                ax=ax2,
                palette="viridis",
                legend=False
            )
            ax2.set_title("Audio Duration Distribution (Seconds) by Emotion")
            ax2.set_xlabel("Emotion")
            ax2.set_ylabel("Duration (s)")
            plt.xticks(rotation=30)
            st.pyplot(fig2)

        eda_col3, eda_col4 = st.columns(2)
        with eda_col3:
            fig3, ax3 = plt.subplots(figsize=(7, 4))
            sns.countplot(
                data=df_stats,
                x="intensity",
                hue="intensity",
                order=df_stats["intensity"].value_counts().index,
                ax=ax3,
                palette="magma",
                legend=False
            )
            ax3.set_title("Distribution by Emotional Intensity")
            ax3.set_xlabel("Intensity Level")
            ax3.set_ylabel("Audio Count")
            st.pyplot(fig3)

        with eda_col4:
            fig4, ax4 = plt.subplots(figsize=(7, 4))
            sns.histplot(
                data=df_stats.dropna(subset=["duration"]),
                x="duration",
                bins=30,
                kde=True,
                ax=ax4,
                color="#2a9d8f"
            )
            ax4.set_title("Overall Audio Duration Histogram")
            ax4.set_xlabel("Duration (s)")
            ax4.set_ylabel("Frequency")
            st.pyplot(fig4)

    # =========================================================================
    # TAB 2: AUDIO SIGNAL & SPECTRAL INSPECTION
    # =========================================================================
    with tab_signal:
        st.subheader("Waveform, Spectrogram, Mel-Spectrogram & MFCC Visualization")

        if uploaded_file is not None:
            selected_audio_source = uploaded_file
            selected_label = f"Uploaded File: {uploaded_file.name}"
        else:
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                sel_emotion = st.selectbox("Filter by Emotion:", ["All"] + sorted(df["emotion"].unique().tolist()), key="sig_emo")
            filtered_df = df if sel_emotion == "All" else df[df["emotion"] == sel_emotion]

            with f_col2:
                sel_intensity = st.selectbox("Filter by Intensity:", ["All"] + sorted(filtered_df["intensity"].unique().tolist()), key="sig_int")
            if sel_intensity != "All":
                filtered_df = filtered_df[filtered_df["intensity"] == sel_intensity]

            with f_col3:
                sel_filename = st.selectbox("Select Audio Sample:", filtered_df["filename"].tolist(), key="sig_file")

            row = filtered_df[filtered_df["filename"] == sel_filename].iloc[0]
            selected_audio_source = row["path"]
            selected_label = f"{row['filename']} | Emotion: {row['emotion']} | Actor: {row['actor_id']} | Intensity: {row['intensity']}"

        st.markdown(f"**Currently Inspecting:** `{selected_label}`")

        try:
            if isinstance(selected_audio_source, str):
                if not os.path.exists(selected_audio_source):
                    df = ensure_release_dataset(RELEASE_ZIP_URL)
                    st.rerun()
                with open(selected_audio_source, "rb") as f:
                    st.audio(f.read(), format="audio/wav")
                y_sig, sr_sig = librosa.load(selected_audio_source, sr=16000, mono=True)
            else:
                selected_audio_source.seek(0)
                st.audio(selected_audio_source, format="audio/wav")
                selected_audio_source.seek(0)
                y_sig, sr_sig = librosa.load(selected_audio_source, sr=16000, mono=True)

            s_col1, s_col2 = st.columns(2)
            with s_col1:
                fig_w, ax_w = plt.subplots(figsize=(9, 3.5))
                librosa.display.waveshow(y_sig, sr=sr_sig, ax=ax_w, color="#1f77b4")
                ax_w.set_title("Time-Domain Waveform")
                ax_w.set_xlabel("Time (s)")
                ax_w.set_ylabel("Amplitude")
                st.pyplot(fig_w)

                fig_mel, ax_mel = plt.subplots(figsize=(9, 3.5))
                S_mel = librosa.feature.melspectrogram(y=y_sig, sr=sr_sig, n_mels=64)
                S_mel_db = librosa.power_to_db(S_mel, ref=np.max)
                img_mel = librosa.display.specshow(S_mel_db, sr=sr_sig, x_axis="time", y_axis="mel", ax=ax_mel)
                fig_mel.colorbar(img_mel, ax=ax_mel, format="%+2.0f dB")
                ax_mel.set_title("Mel-Spectrogram (64 Mel Bands)")
                st.pyplot(fig_mel)

            with s_col2:
                fig_sp, ax_sp = plt.subplots(figsize=(9, 3.5))
                D = librosa.amplitude_to_db(np.abs(librosa.stft(y_sig)), ref=np.max)
                img_sp = librosa.display.specshow(D, sr=sr_sig, x_axis="time", y_axis="hz", ax=ax_sp)
                fig_sp.colorbar(img_sp, ax=ax_sp, format="%+2.0f dB")
                ax_sp.set_title("STFT Spectrogram (dB)")
                st.pyplot(fig_sp)

                fig_mfcc, ax_mfcc = plt.subplots(figsize=(9, 3.5))
                mfccs = librosa.feature.mfcc(y=y_sig, sr=sr_sig, n_mfcc=20)
                img_mfcc = librosa.display.specshow(mfccs, sr=sr_sig, x_axis="time", ax=ax_mfcc)
                fig_mfcc.colorbar(img_mfcc, ax=ax_mfcc)
                ax_mfcc.set_title("MFCCs (20 Coefficients)")
                ax_mfcc.set_ylabel("MFCC Index")
                st.pyplot(fig_mfcc)

        except Exception as e:
            st.error(f"Error visualizing signal: {e}")

    # =========================================================================
    # TAB 3: MODELING SCHEME & PIPELINE ARCHITECTURE
    # =========================================================================
    with tab_scheme:
        st.subheader("End-to-End Speech Emotion Recognition (SER) Modeling Scheme")

        st.markdown("""
        ### 1. Pipeline Workflow
        ```text
        [Raw WAV Audio (16kHz Mono)]
                │
                ▼
        [1. Preprocessing & Silence Trimming (librosa.effects.trim, top_db=25)]
                │
                ▼
        [2. Acoustic Feature Extraction]
           ├── MFCCs (Mean & Std across frames)       -> Vocal tract shape & timbre
           ├── Chroma STFT (12 pitch classes)         -> Harmonic & pitch contour
           ├── Log-Mel Spectrogram (32 bands)         -> Perceptual frequency energy
           ├── Zero Crossing Rate (Mean & Std)        -> Voiced vs. unvoiced speech ratio
           └── Root Mean Square Energy (Mean & Std)   -> Vocal loudness & intensity
                │
                ▼
        [3. Stratified Train / Test Split & StandardScaler Normalization]
                │
                ▼
        [4. Multi-Class Emotion Classification (6 Classes)]
           ├── Random Forest Classifier
           ├── Support Vector Machine (RBF / Linear Kernel)
           ├── XGBoost Classifier
           ├── K-Nearest Neighbors (KNN)
           └── Multi-Layer Perceptron (MLP Neural Network)
                │
                ▼
        [5. Evaluation Metrics & Live Inference]
           └── Accuracy, Macro Precision/Recall/F1, Confusion Matrix, Class Probabilities
        ```
        """)

        st.markdown("### 2. Feature Engineering & Model Comparison Matrix")
        scheme_df = pd.DataFrame([
            {
                "Stage / Component": "Audio Resampling & Trimming",
                "Method / Technique": "16,000 Hz Mono + 25 dB Silence Trim",
                "Purpose in SER": "Standardizes sample rate across actors and removes dead air before/after utterances."
            },
            {
                "Stage / Component": "MFCC (Mean + Std)",
                "Method / Technique": "20–40 Cepstral Coefficients",
                "Purpose in SER": "Captures vocal tract resonance and timbre changes caused by emotional tension."
            },
            {
                "Stage / Component": "Log-Mel & Chroma",
                "Method / Technique": "32 Mel Bands + 12 Chroma Bins",
                "Purpose in SER": "Captures pitch elevation (e.g., Anger/Happy) vs. pitch flattening (e.g., Sad/Neutral)."
            },
            {
                "Stage / Component": "ZCR & RMS Energy",
                "Method / Technique": "Frame-level Mean & Std",
                "Purpose in SER": "Distinguishes high-energy/high-intensity emotions from low-energy speech."
            },
            {
                "Stage / Component": "Feature Scaling",
                "Method / Technique": "StandardScaler (Zero Mean, Unit Variance)",
                "Purpose in SER": "Prevents high-magnitude Mel dB features from dominating ZCR/MFCC features in SVM/MLP."
            },
            {
                "Stage / Component": "Classifiers",
                "Method / Technique": "SVM (RBF), XGBoost, Random Forest, MLP, KNN",
                "Purpose in SER": "Compares tree ensembles, kernel margins, and neural networks on tabular acoustic vectors."
            }
        ])
        st.table(scheme_df)

    # =========================================================================
    # TAB 4: MODEL TRAINING & EVALUATION
    # =========================================================================
    with tab_train:
        st.subheader("Train & Evaluate Emotion Classification Models")

        cfg_col1, cfg_col2, cfg_col3 = st.columns(3)
        with cfg_col1:
            st.markdown("**1. Dataset Sampling & Split**")
            max_samples_per_class = st.slider(
                "Samples per emotion class (for speed):",
                min_value=50,
                max_value=min(1000, int(df["emotion"].value_counts().min())),
                value=min(200, int(df["emotion"].value_counts().min())),
                step=50,
                help="Using 200 per class (1,200 files) extracts features in ~15 seconds on Streamlit Cloud."
            )
            test_size = st.slider("Test Set Ratio:", 0.10, 0.40, 0.20, 0.05)
            use_scaler = st.checkbox("Apply StandardScaler", value=True)

        with cfg_col2:
            st.markdown("**2. Acoustic Feature Selection**")
            n_mfcc = st.slider("Number of MFCCs:", 13, 40, 20)
            use_mfcc = st.checkbox("MFCC (Mean & Std)", value=True)
            use_chroma = st.checkbox("Chroma STFT", value=True)
            use_mel = st.checkbox("Log-Mel Spectrogram", value=True)
            use_zcr = st.checkbox("Zero Crossing Rate (ZCR)", value=True)
            use_rms = st.checkbox("RMS Energy", value=True)

        with cfg_col3:
            st.markdown("**3. Classifier Selection & Hyperparameters**")
            model_choice = st.selectbox(
                "Choose Classifier:",
                [
                    "Support Vector Machine (SVM - RBF)",
                    "XGBoost Classifier",
                    "Random Forest Classifier",
                    "MLP Neural Network",
                    "K-Nearest Neighbors (KNN)",
                    "Compare All Models"
                ]
            )
            if "Random Forest" in model_choice:
                n_estimators = st.slider("RF Trees (n_estimators):", 50, 300, 150, 25)
            elif "SVM" in model_choice:
                svm_c = st.select_slider("SVM Regularization (C):", options=[0.1, 1.0, 5.0, 10.0, 20.0], value=10.0)
            elif "XGBoost" in model_choice:
                xgb_lr = st.select_slider("XGB Learning Rate:", options=[0.01, 0.05, 0.1, 0.2], value=0.1)
            elif "KNN" in model_choice:
                knn_k = st.slider("Neighbors (K):", 3, 15, 5, 2)
            elif "MLP" in model_choice:
                mlp_iter = st.slider("Max Iterations:", 200, 800, 400, 100)

        if not any([use_mfcc, use_chroma, use_mel, use_zcr, use_rms]):
            st.warning("Please select at least one acoustic feature group.")
        else:
            if st.button("🚀 Extract Features & Train Model", type="primary"):
                if not os.path.exists(df["path"].iloc[0]):
                    df = ensure_release_dataset(RELEASE_ZIP_URL)

                # Pandas-version-safe balanced sampling
                sampled_parts = [
                    grp.sample(n=min(len(grp), max_samples_per_class), random_state=42)
                    for _, grp in df.groupby("emotion")
                ]
                df_sampled = pd.concat(sampled_parts, ignore_index=True)

                X, y_raw, first_error = extract_dataset_features(
                    df_sampled, n_mfcc, use_mfcc, use_chroma, use_mel, use_zcr, use_rms
                )

                if len(X) == 0:
                    st.error(f"Feature extraction failed for all {len(df_sampled)} audio files. First error: `{first_error}`")
                    st.stop()

                le = LabelEncoder()
                y = le.fit_transform(y_raw)
                class_names = le.classes_

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=y
                )

                scaler = StandardScaler() if use_scaler else None
                if scaler is not None:
                    X_train_proc = scaler.fit_transform(X_train)
                    X_test_proc = scaler.transform(X_test)
                else:
                    X_train_proc = X_train
                    X_test_proc = X_test

                def build_models():
                    return {
                        "Support Vector Machine (SVM - RBF)": SVC(
                            C=svm_c if "SVM" in model_choice else 10.0,
                            kernel="rbf",
                            probability=True,
                            random_state=42
                        ),
                        "XGBoost Classifier": XGBClassifier(
                            n_estimators=150,
                            learning_rate=xgb_lr if "XGBoost" in model_choice else 0.1,
                            max_depth=6,
                            random_state=42,
                            eval_metric="mlogloss"
                        ),
                        "Random Forest Classifier": RandomForestClassifier(
                            n_estimators=n_estimators if "Random Forest" in model_choice else 150,
                            random_state=42,
                            n_jobs=-1
                        ),
                        "MLP Neural Network": MLPClassifier(
                            hidden_layer_sizes=(256, 128),
                            max_iter=mlp_iter if "MLP" in model_choice else 400,
                            random_state=42
                        ),
                        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(
                            n_neighbors=knn_k if "KNN" in model_choice else 5,
                            weights="distance"
                        )
                    }

                all_models = build_models()

                if model_choice == "Compare All Models":
                    results = []
                    best_acc = -1
                    best_model = None
                    best_name = ""
                    best_preds = None

                    with st.spinner("Training and benchmarking all 5 classifiers..."):
                        for name, clf in all_models.items():
                            clf.fit(X_train_proc, y_train)
                            preds = clf.predict(X_test_proc)
                            acc = accuracy_score(y_test, preds)
                            prec = precision_score(y_test, preds, average="macro", zero_division=0)
                            rec = recall_score(y_test, preds, average="macro", zero_division=0)
                            f1 = f1_score(y_test, preds, average="macro", zero_division=0)
                            results.append({
                                "Model": name,
                                "Accuracy": round(acc * 100, 2),
                                "Macro Precision": round(prec * 100, 2),
                                "Macro Recall": round(rec * 100, 2),
                                "Macro F1-Score": round(f1 * 100, 2)
                            })
                            if acc > best_acc:
                                best_acc = acc
                                best_model = clf
                                best_name = name
                                best_preds = preds

                    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
                    st.success(f"Benchmark Complete! Best Model: **{best_name}** ({best_acc * 100:.2f}% Accuracy)")
                    st.dataframe(results_df, use_container_width=True)

                    st.session_state["trained_model"] = best_model
                    st.session_state["trained_model_name"] = best_name
                    st.session_state["scaler"] = scaler
                    st.session_state["label_encoder"] = le
                    st.session_state["feature_config"] = (n_mfcc, use_mfcc, use_chroma, use_mel, use_zcr, use_rms)

                    c_col1, c_col2 = st.columns(2)
                    with c_col1:
                        fig_cmp, ax_cmp = plt.subplots(figsize=(7, 4))
                        sns.barplot(data=results_df, x="Accuracy", y="Model", hue="Model", palette="viridis", ax=ax_cmp, legend=False)
                        ax_cmp.set_title("Model Accuracy Comparison (%)")
                        ax_cmp.set_xlim(0, 100)
                        st.pyplot(fig_cmp)

                    with c_col2:
                        cm = confusion_matrix(y_test, best_preds)
                        fig_cm, ax_cm = plt.subplots(figsize=(7, 5))
                        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax_cm)
                        ax_cm.set_title(f"Confusion Matrix ({best_name})")
                        ax_cm.set_xlabel("Predicted Emotion")
                        ax_cm.set_ylabel("True Emotion")
                        st.pyplot(fig_cm)

                else:
                    clf = all_models[model_choice]
                    with st.spinner(f"Training {model_choice}..."):
                        clf.fit(X_train_proc, y_train)
                        y_pred = clf.predict(X_test_proc)

                    acc = accuracy_score(y_test, y_pred)
                    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
                    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
                    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

                    st.session_state["trained_model"] = clf
                    st.session_state["trained_model_name"] = model_choice
                    st.session_state["scaler"] = scaler
                    st.session_state["label_encoder"] = le
                    st.session_state["feature_config"] = (n_mfcc, use_mfcc, use_chroma, use_mel, use_zcr, use_rms)

                    st.success(f"Model **{model_choice}** trained on {len(X_train)} samples and evaluated on {len(X_test)} test samples (Feature Vector Dim: {X.shape[1]}).")

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Test Accuracy", f"{acc * 100:.2f}%")
                    m2.metric("Macro Precision", f"{prec * 100:.2f}%")
                    m3.metric("Macro Recall", f"{rec * 100:.2f}%")
                    m4.metric("Macro F1-Score", f"{f1 * 100:.2f}%")

                    eval_col1, eval_col2 = st.columns(2)
                    with eval_col1:
                        cm = confusion_matrix(y_test, y_pred)
                        fig_cm, ax_cm = plt.subplots(figsize=(6.5, 5))
                        sns.heatmap(
                            cm,
                            annot=True,
                            fmt="d",
                            cmap="Blues",
                            xticklabels=class_names,
                            yticklabels=class_names,
                            ax=ax_cm
                        )
                        ax_cm.set_title(f"Confusion Matrix - {model_choice}")
                        ax_cm.set_xlabel("Predicted Label")
                        ax_cm.set_ylabel("True Label")
                        st.pyplot(fig_cm)

                    with eval_col2:
                        st.markdown("**Per-Class Classification Report**")
                        report_dict = classification_report(
                            y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
                        )
                        report_df = pd.DataFrame(report_dict).transpose()
                        st.dataframe(report_df.round(3), use_container_width=True)

    # =========================================================================
    # TAB 5: LIVE EMOTION PREDICTION (INFERENCE)
    # =========================================================================
    with tab_predict:
        st.subheader("Real-Time Speech Emotion Prediction")

        if "trained_model" not in st.session_state:
            st.info("If you haven't done so in **Tab 4 (Model Training & Evaluation)**, please do it first and then come back to see the results")
        else:
            model = st.session_state["trained_model"]
            model_name = st.session_state["trained_model_name"]
            scaler = st.session_state["scaler"]
            le = st.session_state["label_encoder"]
            feat_cfg = st.session_state["feature_config"]

            st.caption(f"Active Model: **{model_name}**")

            pred_mode = st.radio(
                "Choose audio source for prediction:",
                ["Pick from CREMA-D Dataset", "Use Uploaded .wav File from Sidebar"],
                horizontal=True
            )

            target_audio = None
            ground_truth = None

            if pred_mode == "Pick from CREMA-D Dataset":
                p_col1, p_col2 = st.columns(2)
                with p_col1:
                    p_emo = st.selectbox("Filter Emotion:", ["All"] + sorted(df["emotion"].unique().tolist()), key="pred_emo")
                p_df = df if p_emo == "All" else df[df["emotion"] == p_emo]
                with p_col2:
                    p_file = st.selectbox("Select Audio Sample:", p_df["filename"].tolist(), key="pred_file")

                p_row = p_df[p_df["filename"] == p_file].iloc[0]
                target_audio = p_row["path"]
                ground_truth = p_row["emotion"]
            else:
                if uploaded_file is not None:
                    target_audio = uploaded_file
                else:
                    st.warning("Upload a `.wav` file in the left sidebar under **Custom Audio Input**.")

            if target_audio is not None:
                if isinstance(target_audio, str):
                    if not os.path.exists(target_audio):
                        df = ensure_release_dataset(RELEASE_ZIP_URL)
                        st.rerun()
                    with open(target_audio, "rb") as f:
                        st.audio(f.read(), format="audio/wav")
                else:
                    target_audio.seek(0)
                    st.audio(target_audio, format="audio/wav")

                feat_vec = extract_single_audio_features(target_audio, *feat_cfg).reshape(1, -1)
                if scaler is not None:
                    feat_vec = scaler.transform(feat_vec)

                pred_idx = model.predict(feat_vec)[0]
                pred_label = le.inverse_transform([pred_idx])[0]

                res_col1, res_col2 = st.columns(2)
                res_col1.metric("Predicted Emotion", pred_label)
                if ground_truth:
                    match_status = "Match" if pred_label == ground_truth else " Mismatch"
                    res_col2.metric("Actual Ground Truth", f"{ground_truth} ({match_status})")

                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(feat_vec)[0]
                    prob_df = pd.DataFrame({
                        "Emotion": le.classes_,
                        "Confidence (%)": np.round(probs * 100, 2)
                    }).sort_values(by="Confidence (%)", ascending=False)

                    fig_prob, ax_prob = plt.subplots(figsize=(8, 3.5))
                    sns.barplot(data=prob_df, x="Confidence (%)", y="Emotion", hue="Emotion", palette="viridis", ax=ax_prob, legend=False)
                    ax_prob.set_title("Class Prediction Confidence (%)")
                    ax_prob.set_xlim(0, 100)
                    st.pyplot(fig_prob)
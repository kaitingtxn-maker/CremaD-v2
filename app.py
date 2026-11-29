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

st.set_page_config(
    page_title="CREMA-D Audio Emotion Analysis",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ CREMA-D Audio Emotion Analysis Dashboard")

RELEASE_ZIP_URL = "https://github.com/kaitingtxn-maker/CremaD-v2/releases/download/zip/CREMA-D-1.0.zip"

with st.expander("📌 Dashboard Summary & Features", expanded=True):
    st.markdown("""
    * **Cloud-Hosted Dataset Support:** Automatically downloads, extracts, and caches the full CREMA-D `.zip` archive from GitHub Releases on startup.
    * **Metadata Parsing:** Automatically extracts actor ID, sentence code, emotion label (Anger, Disgust, Fear, Happy, Neutral, Sad), and emotional intensity directly from standard CREMA-D filenames.
    * **Interactive Audio Inspection:** Provides built-in browser playback (`st.audio`) with emotion filtering, accompanied by real-time amplitude waveform and decibel-scaled spectrogram plots generated via `librosa`.
    * **Exploratory Data Analysis (EDA):** Displays summary statistics (duration, sample rate, channels) alongside visual distribution charts (emotion count plots and duration boxplots) using `seaborn` and `matplotlib`.
    * **Performance Optimization:** Uses `@st.cache_data` and local temp caching so the archive is only downloaded and extracted once per container lifecycle.
    """)

EMOTION_MAPPING = {
    "ANG": "Anger",
    "DIS": "Disgust",
    "FEA": "Fear",
    "HAP": "Happy",
    "NEU": "Neutral",
    "SAD": "Sad"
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
            "intensity": parts[3]
        }
    return None

def scan_directory(dataset_dir):
    audio_files = glob.glob(os.path.join(dataset_dir, "**", "*.wav"), recursive=True)
    data = []
    lfs_pointer_count = 0

    for file in audio_files:
        # Real CREMA-D .wav files are >10 KB; Git LFS pointers are ~130 bytes
        if os.path.getsize(file) < 1024:
            lfs_pointer_count += 1
            continue
        filename = os.path.basename(file)
        parsed = parse_cremad_filename(filename, file)
        if parsed:
            data.append(parsed)

    if lfs_pointer_count > 0 and not data:
        st.error(
            f"⚠️ Found {lfs_pointer_count} `.wav` files, but they are tiny (~130-byte) Git LFS pointers instead of real audio. "
            "Make sure the uploaded GitHub Release asset contains the actual audio bytes."
        )
    return pd.DataFrame(data)

def ensure_release_dataset(url):
    cache_root = os.path.join(tempfile.gettempdir(), f"cremad_release_{abs(hash(url))}")
    zip_path = os.path.join(cache_root, "CREMA-D.zip")
    extract_dir = os.path.join(cache_root, "extracted")
    marker_file = os.path.join(extract_dir, ".done")

    os.makedirs(cache_root, exist_ok=True)

    # Download ZIP if not cached or if previous download was incomplete
    if not os.path.exists(zip_path) or os.path.getsize(zip_path) < 1024:
        urllib.request.urlretrieve(url, zip_path)

    # Extract WAV files if not already extracted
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

# --- Auto-Load Dataset from GitHub Release ---
df = pd.DataFrame()
st.sidebar.header("📂 Dataset Status")

try:
    with st.spinner("Downloading & extracting CREMA-D dataset from GitHub Release (first load may take ~15–30s)..."):
        df = ensure_release_dataset(RELEASE_ZIP_URL)
    if not df.empty:
        st.sidebar.success(f"Loaded {len(df):,} audio files from GitHub Release.")
    else:
        st.sidebar.error("Archive downloaded, but no valid `.wav` files were found.")
except Exception as e:
    st.sidebar.error(f"Failed to download dataset from release URL: {e}")

# Optional single file test in sidebar
st.sidebar.divider()
st.sidebar.subheader("🧪 Test Custom Audio")
uploaded_file = st.sidebar.file_uploader("Upload a single .wav file (optional):", type=["wav"])

selected_audio_source = None
selected_label = ""

# --- Main Dashboard ---
if not df.empty:
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Audio Files", len(df))
    col2.metric("Unique Actors", df["actor_id"].nunique())
    col3.metric("Emotion Categories", df["emotion"].nunique())

    st.divider()

    tab1, tab2 = st.tabs(["🔊 Audio Player & Signal Inspection", "📊 Exploratory Data Analysis (EDA)"])

    with tab1:
        if uploaded_file is not None:
            selected_audio_source = uploaded_file
            selected_label = f"Uploaded: {uploaded_file.name}"
        else:
            st.subheader("Select & Play Audio Sample")
            filter_col1, filter_col2 = st.columns(2)
            with filter_col1:
                selected_emotion = st.selectbox("Filter by Emotion:", ["All"] + sorted(df["emotion"].unique().tolist()))
            
            filtered_df = df if selected_emotion == "All" else df[df["emotion"] == selected_emotion]
            
            with filter_col2:
                selected_filename = st.selectbox("Select Audio File:", filtered_df["filename"].tolist())

            file_row = filtered_df[filtered_df["filename"] == selected_filename].iloc[0]
            selected_audio_source = file_row["path"]
            selected_label = f"{file_row['filename']} | Emotion: {file_row['emotion']} | Actor: {file_row['actor_id']} | Intensity: {file_row['intensity']}"

    with tab2:
        st.subheader("Dataset Overview & Distribution")
        st.dataframe(df.head(10), use_container_width=True)

        with st.spinner("Reading audio file durations & properties..."):
            df_stats = extract_audio_properties(df)

        st.markdown("**Audio Properties Summary**")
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
            ax1.set_title("Distribusi Data Berdasarkan Kategori Emosi")
            ax1.set_xlabel("Kategori Emosi")
            ax1.set_ylabel("Jumlah Audio")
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
            ax2.set_title("Distribusi Durasi Audio Berdasarkan Emosi")
            ax2.set_xlabel("Kategori Emosi")
            ax2.set_ylabel("Durasi (detik)")
            plt.xticks(rotation=30)
            st.pyplot(fig2)

elif uploaded_file is not None:
    selected_audio_source = uploaded_file
    selected_label = f"Uploaded: {uploaded_file.name}"

# --- Audio Playback & Visualization Section ---
if selected_audio_source is not None:
    st.markdown(f"**Currently Loaded:** `{selected_label}`")
    
    try:
        if isinstance(selected_audio_source, str):
            if not os.path.exists(selected_audio_source):
                st.warning("Audio cache expired. Refreshing dataset...")
                st.rerun()
            with open(selected_audio_source, "rb") as f:
                audio_bytes = f.read()
            st.audio(audio_bytes, format="audio/wav")
            audio, sr = librosa.load(selected_audio_source, sr=16000, mono=True)
        else:
            selected_audio_source.seek(0)
            st.audio(selected_audio_source, format="audio/wav")
            selected_audio_source.seek(0)
            audio, sr = librosa.load(selected_audio_source, sr=16000, mono=True)

        viz_col1, viz_col2 = st.columns(2)

        with viz_col1:
            st.markdown("**Waveform Audio**")
            fig_wave, ax_wave = plt.subplots(figsize=(10, 4))
            librosa.display.waveshow(audio, sr=sr, ax=ax_wave, color="#1f77b4")
            ax_wave.set_title("Waveform Audio")
            ax_wave.set_xlabel("Waktu (detik)")
            ax_wave.set_ylabel("Amplitudo")
            st.pyplot(fig_wave)

        with viz_col2:
            st.markdown("**Spectrogram Audio**")
            D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
            fig_spec, ax_spec = plt.subplots(figsize=(10, 4))
            img = librosa.display.specshow(D, sr=sr, x_axis="time", y_axis="hz", ax=ax_spec)
            fig_spec.colorbar(img, ax=ax_spec, format="%+2.0f dB")
            ax_spec.set_title("Spectrogram Audio")
            st.pyplot(fig_spec)

    except Exception as e:
        st.error(f"Could not decode this audio file (`{selected_label}`). Error: {e}")

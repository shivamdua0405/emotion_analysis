# 🚀 Complete Setup Guide

## Quick Start for New Users

This guide will help you set up the **Multi-Face Video Emotion Analysis System** from scratch.

---

## 📋 Prerequisites

- **Python 3.11** (recommended) or Python 3.8+
- **Windows** (tested) / Linux / macOS
- **No GPU required** - runs on CPU
- ~5GB disk space for models and dependencies

---

## ⚡ Installation (Step-by-Step)

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/shivamdua0405/emotion_analysis.git
cd emotion_analysis
```

### 2️⃣ Create Virtual Environment (Recommended)

**Windows PowerShell:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**This will install:**
- Deep learning frameworks: TensorFlow, PyTorch
- Face detection: DeepFace, RetinaFace
- Audio processing: librosa, soundfile, moviepy
- Speech emotion: transformers (Wav2Vec2 models)
- UI: Streamlit, Plotly
- Video processing: OpenCV

**⏱️ Installation time:** 5-10 minutes (depending on internet speed)

**💾 Download size:** ~2-3 GB

---

## 🎬 First Run

### Option 1: Web Interface (Recommended)

```bash
streamlit run src/ui/multi_face_app.py --server.port 8502
```

**The app will:**
1. Download required AI models automatically (~1-2 GB, one-time only)
2. Open in your browser at `http://localhost:8502`
3. Show upload interface (supports up to 2GB video files)

### Option 2: Command Line

```bash
python main.py videos/your_video.mp4
```

---

## 📁 Project Structure

```
emotion_analysis/
├── src/
│   ├── detection/          # Face detection (RetinaFace, MTCNN, SSD, OpenCV)
│   ├── tracking/           # Face tracking via embeddings
│   ├── emotion/            # Emotion analysis & coherence metrics
│   ├── audio/              # Speech & music emotion (V2 = state-of-the-art)
│   ├── video/              # Video processing utilities
│   └── ui/                 # Streamlit apps
│       ├── app.py          # Single-face UI (legacy)
│       └── multi_face_app.py  # Multi-face UI ⭐ (recommended)
├── videos/                 # Place your videos here
├── requirements.txt        # All dependencies
└── README.md              # Full documentation
```

---

## 🎯 Usage Guide

### **Upload a Video**
1. Go to **Tab 1: Upload Video**
2. Click "Choose a video file"
3. Supported formats: MP4, AVI, MOV, MKV, WebM
4. Max size: **2GB**

### **Detect & Select Faces**
1. After upload, click "Extract First Frame & Detect Faces"
2. Go to **Tab 2: Select Faces**
3. Choose one or more people to track
4. Click "Process Selected Faces"

### **View Results**
1. **Tab 3: Results** - Emotion timelines per person
2. **Tab 4: Coherence Analysis** - Multi-face agreement metrics
3. **Tab 5: Audio Analysis** - Speech & music emotions

### **Export Data**
- **JSON**: Structured timeline data
- **CSV**: Tabular format for Excel/analysis

---

## 🔧 Configuration

### Detector Backend (Sidebar Settings)

| Backend | Speed | Accuracy | Best For |
|---------|-------|----------|----------|
| **RetinaFace** | Slow | ⭐⭐⭐⭐⭐ | Small/angled faces (recommended) |
| **MTCNN** | Medium | ⭐⭐⭐⭐ | Good balance |
| **SSD** | Fast | ⭐⭐⭐ | Clear frontal faces |
| **OpenCV** | Very Fast | ⭐⭐ | Quick testing |

### Audio Analysis

Enable/disable in sidebar:
- ✅ **Speech Emotion Recognition** - Wav2Vec2 transformer model
- ✅ **Music Mood Analysis** - Arousal-valence model

---

## 📦 What Gets Downloaded Automatically?

When you first run the app, these models download automatically:

### Face Detection Models (~200 MB)
- RetinaFace weights
- MTCNN weights  
- DeepFace models

### Emotion Recognition (~500 MB)
- Facial emotion CNN
- FaceNet embeddings

### Speech Emotion Models (~1.3 GB, optional)
- Wav2Vec2-Large-XLSR-EN-Speech-Emotion (~1.27 GB)
- Downloaded only when using audio analysis

**Total first-time download:** ~2 GB

**Cache location:**
- Windows: `C:\Users\<YourName>\.deepface\`
- Linux/Mac: `~/.deepface/`

---

## 🐛 Troubleshooting

### Issue: "Import error: No module named 'librosa'"
```bash
pip install librosa soundfile
```

### Issue: "FFmpeg not found"
- Already bundled via `imageio-ffmpeg`
- Or install: `winget install ffmpeg` (Windows)

### Issue: "Out of memory"
- Reduce video resolution
- Use lower detector (SSD/OpenCV instead of RetinaFace)
- Process shorter clips

### Issue: Models downloading slowly
- One-time download, be patient
- Models are cached permanently
- Can download manually from HuggingFace if needed

### Issue: Streamlit won't start
```bash
# Check port availability
netstat -ano | findstr :8502

# Try different port
streamlit run src/ui/multi_face_app.py --server.port 8503
```

---

## 🎓 For Your Report/Presentation

### Key Features to Highlight:
1. **Multi-face tracking** - Track multiple people simultaneously
2. **State-of-the-art audio analysis** - Wav2Vec2 speech emotion + music mood
3. **Coherence validation** - Novel multi-face agreement metric
4. **Zero manual labeling** - Fully automated pipeline
5. **CPU-only** - No expensive GPU needed

### Technologies Used:
- **Deep Learning:** TensorFlow, PyTorch, transformers
- **Face Analysis:** DeepFace, RetinaFace, FaceNet
- **Audio Processing:** librosa, Wav2Vec2
- **UI:** Streamlit, Plotly
- **Video Processing:** OpenCV, MoviePy

---

## 📞 Need Help?

1. Check the full [README.md](README.md)
2. See [INSTALL.md](INSTALL.md) for alternative installation methods
3. Check [QUICKSTART.md](QUICKSTART.md) for usage examples

---

## ✅ System Requirements Summary

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | Dual-core 2.0 GHz | Quad-core 3.0+ GHz |
| **RAM** | 8 GB | 16 GB |
| **Storage** | 5 GB free | 10 GB free |
| **Python** | 3.8 | 3.11 |
| **Internet** | For first-time model download | - |

---

**🎉 You're all set! Run the app and start analyzing emotions!**

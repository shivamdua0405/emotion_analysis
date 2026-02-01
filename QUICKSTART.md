# Quick Start Guide

## Project Complete! 🎉

Your video emotion analysis system is ready. Here's what has been built:

### ✅ Components Implemented

1. **Face Detection** - Automatically detects faces using DeepFace
2. **Character Selection** - Selects main character from first scene (10 seconds)
3. **Face Tracking** - Tracks selected character throughout video using face embeddings
4. **Emotion Analysis** - Detects 7 emotions (happy, sad, angry, fear, surprise, disgust, neutral)
5. **Timeline Generation** - Creates timestamped emotion segments
6. **Web UI** - Streamlit interface with visualizations
7. **CLI Tool** - Command-line processing option

### 📁 Project Structure

```
emotion_analysis/
├── src/
│   ├── detection/           # Face detection & character selection
│   ├── tracking/            # Face tracking with embeddings
│   ├── emotion/             # Emotion analysis & timeline
│   ├── video/               # Video processing utilities
│   └── ui/                  # Streamlit web interface
├── videos/                  # 👈 PUT YOUR VIDEO HERE
├── data/results/            # Processing outputs
├── main.py                  # CLI interface
├── requirements.txt         # Dependencies
├── README.md                # Full documentation
└── INSTALL.md               # Installation guide
```

### 🚀 Next Steps

1. **Install Dependencies**

   Due to Windows compatibility, you need to install `dlib` first:
   
   ```powershell
   # Try the pre-built wheel first (easiest):
   pip install https://github.com/jloh02/dlib/releases/download/v19.22/dlib-19.22.99-cp311-cp311-win_amd64.whl
   ```
   
   If that doesn't work, see [INSTALL.md](INSTALL.md) for CMake installation.
   
   Then install the rest:
   ```powershell
   pip install --no-cache-dir -r requirements.txt
   ```

2. **Add Your Video**

   Place your 30-second video in the `videos` folder:
   ```powershell
   # Example: videos/sample.mp4
   ```

3. **Run the Application**

   **Option A: Web UI** (Recommended)
   ```powershell
   streamlit run src/ui/app.py
   ```
   Open browser to `http://localhost:8501`
   
   **Option B: Command Line**
   ```powershell
   python main.py videos/your_video.mp4
   ```

### 🎯 Features

- **Automatic Character Detection**: Selects main character from first scene
- **Continuous Tracking**: Tracks character through entire video
- **Emotion Timeline**: Creates segments like "0:01-0:15: happy, 0:16-0:30: sad"
- **Interactive UI**: Video player, charts, timeline visualization
- **Export Options**: JSON and CSV formats
- **Progress Tracking**: Real-time progress updates
- **CPU Optimized**: Works without GPU

### ⚙️ Performance Settings

Adjust in the UI sidebar or CLI:

- **Sample FPS**: 2 (default) - Higher = more accurate but slower
- **Smoothing Window**: 3 seconds - Larger = smoother transitions
- **Confidence Threshold**: 0.3 - Higher = only high-confidence predictions

### 📊 Expected Output

```
Emotion Timeline Report
============================================================
1. 00:01 - 00:15: Happy (confidence: 0.85)
2. 00:15 - 00:28: Sad (confidence: 0.72)
3. 00:28 - 00:30: Neutral (confidence: 0.68)
============================================================
Total segments: 3
```

Plus:
- Interactive timeline charts
- Emotion distribution pie chart
- Main character visualization
- JSON/CSV exports

### 🐛 Common Issues

**Installation fails?**
- See [INSTALL.md](INSTALL.md) for detailed troubleshooting
- Most issues are dlib-related (needs CMake + Visual Studio Build Tools)

**Processing slow?**
- Reduce `sample_fps` to 1
- Expected: ~1-2x real-time speed on CPU

**No faces detected?**
- Ensure clear face visibility in first 10 seconds
- Check video quality and lighting

### 📚 Documentation

- **README.md** - Complete project documentation
- **INSTALL.md** - Installation troubleshooting
- **This file** - Quick start guide

### 🎓 For Your Project Report

The system uses:
- **DeepFace** for face detection and emotion recognition
- **face_recognition** for character tracking (128-D embeddings)
- **OpenCV** for video processing
- **Streamlit** for UI
- **TensorFlow** for deep learning models

### 💡 Tips

1. **Test with your 30s video first** to validate accuracy
2. **Tune parameters** based on results
3. **Character must appear in first 10 seconds**
4. **Processing time ~= video length** on CPU
5. **Export results** for your project report

---

**Ready to test?** Add your video to the `videos` folder and run:

```powershell
streamlit run src/ui/app.py
```

Good luck with your final year project! 🎓

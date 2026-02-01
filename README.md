# Video Emotion Analysis System 🎭

A comprehensive emotion analysis system that tracks a character throughout a video and analyzes their emotional states over time. Built for NLP final year college project.

## Features

- **Character Detection**: Automatically identifies the main character from the first scene
- **Face Tracking**: Tracks the selected character throughout the entire video using face embeddings
- **Emotion Analysis**: Detects 7 emotions (happy, sad, angry, fear, surprise, disgust, neutral)
- **Timeline Generation**: Creates timestamped emotion segments (e.g., "0:01-5:30: happy, 6:00-12:23: angry")
- **Interactive UI**: Streamlit-based web interface with video player and emotion visualizations
- **Export Options**: JSON and CSV export for further analysis

## System Architecture

```
emotion_analysis/
├── src/
│   ├── detection/          # Face detection and character selection
│   ├── tracking/           # Face tracking using embeddings
│   ├── emotion/            # Emotion analysis and timeline building
│   ├── video/              # Video processing utilities
│   └── ui/                 # Streamlit UI application
├── videos/                 # Place your video files here
├── data/results/          # Processing results and exports
├── main.py                # CLI interface
└── requirements.txt       # Dependencies
```

## Technology Stack

- **Face Detection**: DeepFace with OpenCV backend (optimized for CPU)
- **Face Tracking**: face_recognition library (128-D embeddings)
- **Emotion Recognition**: DeepFace emotion module (7 emotions)
- **Video Processing**: OpenCV (2-3 fps sampling for efficiency)
- **UI Framework**: Streamlit with Plotly visualizations
- **Deep Learning**: TensorFlow/Keras (CPU-optimized)

## Installation

### Prerequisites

- Python 3.8 or higher
- Windows OS
- No GPU required (CPU-optimized)

### Setup Steps

1. **Clone or navigate to the project directory**:
   ```powershell
   cd c:\emotion_analysis
   ```

2. **Create a virtual environment** (recommended):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

   **Note**: If you encounter issues installing `face-recognition` on Windows, you may need to install CMake and dlib first:
   ```powershell
   pip install cmake
   pip install dlib
   pip install face-recognition
   ```

## Usage

### Option 1: Web UI (Recommended)

1. **Start the Streamlit application**:
   ```powershell
   streamlit run src/ui/app.py
   ```

2. **Open your browser** to the displayed URL (usually `http://localhost:8501`)

3. **Upload a video** using the file uploader

4. **Adjust settings** in the sidebar:
   - Sampling FPS (1-5, default: 2)
   - Smoothing window (1-10 seconds, default: 3)
   - Confidence threshold (0.0-1.0, default: 0.3)

5. **Click "Start Analysis"** and wait for processing

6. **View results**:
   - Emotion timeline visualization
   - Emotion distribution chart
   - Detailed timeline report
   - Export to JSON/CSV

### Option 2: Command Line

Process a video from the command line:

```powershell
python main.py videos/your_video.mp4
```

**Advanced options**:
```powershell
python main.py videos/your_video.mp4 `
  --output-dir data/results `
  --sample-fps 2 `
  --detector opencv `
  --distance-threshold 0.5 `
  --confidence-threshold 0.3 `
  --smoothing-window 3
```

**Parameters**:
- `--output-dir`: Directory to save results (default: `data/results`)
- `--sample-fps`: Frames per second to analyze (default: 2, lower = faster)
- `--detector`: Face detection backend (`opencv`, `mtcnn`, `ssd`, `retinaface`)
- `--distance-threshold`: Face matching threshold (0.4-0.6, default: 0.5)
- `--confidence-threshold`: Minimum emotion confidence (0.0-1.0, default: 0.3)
- `--smoothing-window`: Emotion smoothing window in seconds (default: 3)

## How It Works

### 1. Character Selection
- Analyzes the first 10 seconds of video
- Detects all faces using DeepFace
- Selects the largest/most frequent face as main character
- Generates 128-D face embedding for tracking

### 2. Face Tracking
- Processes video at 2-3 fps (sampling every ~10-15 frames)
- Detects faces in each sampled frame
- Compares face embeddings against reference
- Matches character using distance threshold (≤0.5)

### 3. Emotion Analysis
- Extracts matched character's face region
- Analyzes emotion using DeepFace CNN model
- Returns probabilities for 7 emotions
- Records dominant emotion with confidence score

### 4. Timeline Building
- Applies majority voting smoothing (3-second window)
- Groups consecutive frames with same emotion
- Creates segments with start/end timestamps
- Generates formatted timeline report

## Performance

### Processing Speed (CPU-based)

| Video Length | Estimated Time | Frames Processed |
|--------------|---------------|------------------|
| 30 seconds   | ~30 seconds   | ~60 frames       |
| 5 minutes    | ~5 minutes    | ~600 frames      |
| 30 minutes   | ~20-30 mins   | ~3,600 frames    |
| 2 hours      | ~1.5-2 hours  | ~14,400 frames   |

**Optimization Tips**:
- Lower `sample_fps` for faster processing (1 fps = 2x faster)
- Use `opencv` detector backend (fastest)
- Process videos at lower resolution if needed

## Output Format

### JSON Export
```json
{
  "total_segments": 3,
  "segments": [
    {
      "emotion": "happy",
      "start_time": "00:01",
      "end_time": "00:15",
      "start_seconds": 1.0,
      "end_seconds": 15.0,
      "duration_seconds": 14.0,
      "confidence": 0.85
    },
    {
      "emotion": "sad",
      "start_time": "00:15",
      "end_time": "00:28",
      "start_seconds": 15.0,
      "end_seconds": 28.0,
      "duration_seconds": 13.0,
      "confidence": 0.72
    }
  ]
}
```

### Timeline Report
```
Emotion Timeline Report
============================================================
1. 00:01 - 00:15: Happy (confidence: 0.85)
2. 00:15 - 00:28: Sad (confidence: 0.72)
3. 00:28 - 00:30: Neutral (confidence: 0.68)
============================================================
Total segments: 3
```

## Project Structure Details

### Core Modules

- **`face_detector.py`**: DeepFace wrapper for face detection
- **`character_selector.py`**: Main character selection logic
- **`face_tracker.py`**: Face embedding generation and matching
- **`emotion_analyzer.py`**: Emotion detection using DeepFace
- **`timeline_builder.py`**: Emotion smoothing and segmentation
- **`video_processor.py`**: Video loading and frame sampling
- **`app.py`**: Streamlit UI application

## Troubleshooting

### Common Issues

1. **Face detection fails**:
   - Ensure video has clear face visibility in first 10 seconds
   - Try different detector backend (e.g., `mtcnn` for better accuracy)
   - Check video quality and lighting

2. **Slow processing**:
   - Reduce `sample_fps` to 1
   - Use smaller video resolution
   - Ensure no other heavy processes running

3. **Installation errors**:
   - Install Visual Studio C++ Build Tools for Windows
   - Install CMake: `pip install cmake`
   - Install dlib separately: `pip install dlib`

4. **Memory errors**:
   - Process shorter video segments
   - Reduce `batch_size` in video processor
   - Close other applications

## Future Enhancements

- [ ] GPU acceleration support (CUDA)
- [ ] Multiple character tracking
- [ ] Real-time webcam emotion analysis
- [ ] Additional emotion models (HSEmotion, custom EfficientNet)
- [ ] Scene detection for better character selection
- [ ] Audio emotion analysis integration
- [ ] Video summary generation with highlights

## Academic Context

This project was developed for a 5-credit final year NLP major project with the following requirements:
- ✅ Input: Video of any length
- ✅ Character Selection: Automatic from first scene
- ✅ Emotion Detection: Happy, sad, angry, fear, surprise, disgust, neutral
- ✅ Output: Timestamped emotion segments
- ✅ UI: Unified interface (not terminal-based)
- ✅ Accuracy: State-of-the-art models (DeepFace, face_recognition)

## License

MIT License - Free for academic and personal use.

## Acknowledgments

- **DeepFace**: Unified face recognition and analysis framework
- **face_recognition**: Face encoding library built on dlib
- **OpenCV**: Computer vision library
- **Streamlit**: Rapid web app development framework

## Contact

For questions or issues, please refer to the project documentation or contact your project supervisor.

---

**Built with ❤️ for NLP Final Year Project**

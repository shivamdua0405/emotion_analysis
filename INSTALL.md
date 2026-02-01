# Installation Guide

## Quick Setup (Windows)

### Step 1: Install Dependencies

The project needs several libraries. Some of them require C++ build tools.

#### Option A: Pre-built dlib (Recommended for Windows)

Install dlib from pre-built wheel:

```powershell
pip install https://github.com/jloh02/dlib/releases/download/v19.22/dlib-19.22.99-cp311-cp311-win_amd64.whl
```

Then install the rest:

```powershell
pip install --no-cache-dir -r requirements.txt
```

#### Option B: Install with CMake (if Option A doesn't work)

1. **Install Visual Studio C++ Build Tools**:
   - Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
   - Install "Desktop development with C++"

2. **Install CMake**:
   ```powershell
   winget install cmake
   ```
   OR download from: https://cmake.org/download/
   
   **IMPORTANT**: During installation, select "Add CMake to system PATH"

3. **Restart PowerShell** and verify:
   ```powershell
   cmake --version
   ```

4. **Install dependencies**:
   ```powershell
   pip install --no-cache-dir -r requirements.txt
   ```

### Step 2: Place Your Video

Put your 30-second video in the `videos` folder:

```powershell
# Create the folder if needed
mkdir videos

# Copy your video there
# videos/your_video.mp4
```

### Step 3: Run the Application

#### Option 1: Web UI (Recommended)

```powershell
streamlit run src/ui/app.py
```

Then open your browser to `http://localhost:8501`

#### Option 2: Command Line

```powershell
python main.py videos/your_video.mp4
```

Results will be saved in `data/results/`

## Troubleshooting

### Issue: "CMake is not installed"

**Solution**: Install CMake and add it to PATH (see Step 1, Option B above)

### Issue: "Microsoft Visual C++ 14.0 or greater is required"

**Solution**: Install Visual Studio Build Tools (see Step 1, Option B above)

### Issue: dlib installation fails

**Solution**: Use the pre-built wheel (Option A) or install from pip-installed version:
```powershell
pip install cmake
pip install dlib-bin
```

### Issue: Out of memory during video processing

**Solution**: 
- Reduce `sample_fps` to 1
- Process shorter video segments
- Close other applications

## Verification

After successful installation, test:

```powershell
python -c "import deepface; import cv2; import streamlit; import face_recognition; print('All imports successful!')"
```

## Next Steps

1. **Test with your 30-second video**
2. **Tune parameters** based on results:
   - `sample_fps`: Lower for faster, higher for more accuracy
   - `confidence_threshold`: Higher for more confident predictions
   - `smoothing_window`: Larger for smoother emotion transitions

3. **Scale to longer videos** once satisfied with results

## Expected Performance

| Video Length | Processing Time (CPU) | Frames Analyzed |
|--------------|----------------------|-----------------|
| 30 seconds   | ~30-60 seconds       | ~60 frames      |
| 5 minutes    | ~5-10 minutes        | ~600 frames     |
| 1 hour       | ~30-60 minutes       | ~7,200 frames   |

**Remember**: No GPU acceleration, so processing is proportional to video length at ~1x-2x real-time speed.

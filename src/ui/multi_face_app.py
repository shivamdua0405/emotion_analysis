"""
Multi-Face Emotion Analysis UI with Manual Face Selection.
Allows users to select multiple faces from the first frame and get separate timelines.
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import json
import sys
from datetime import datetime
from typing import List, Dict, Optional
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.detection.face_detector import FaceDetector
from src.tracking.face_tracker import FaceTracker
from src.emotion.emotion_analyzer import EmotionAnalyzer
from src.emotion.timeline_builder import TimelineBuilder
from src.emotion.coherence_analyzer import CoherenceAnalyzer
from src.video.video_processor import VideoProcessor
from src.audio.audio_emotion_analyzer_v2 import AudioEmotionAnalyzerV2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Multi-Face Emotion Analysis",
    page_icon="🎭",
    layout="wide"
)

# Emotion colors for visualization
EMOTION_COLORS = {
    'happy': '#00FF00',
    'sad': '#0000FF',
    'angry': '#FF0000',
    'fear': '#800080',
    'surprise': '#FFFF00',
    'disgust': '#808000',
    'neutral': '#808080'
}

# Face box colors for different people
FACE_COLORS = [
    (0, 255, 0),    # Green - Person 1
    (255, 0, 0),    # Blue - Person 2
    (0, 0, 255),    # Red - Person 3
    (255, 255, 0),  # Cyan - Person 4
    (255, 0, 255),  # Magenta - Person 5
    (0, 255, 255),  # Yellow - Person 6
]


# Available face detector backends
DETECTOR_BACKENDS = {
    'retinaface': '🎯 RetinaFace (Most Accurate - Recommended)',
    'mtcnn': '⚡ MTCNN (Good Balance)',
    'ssd': '🚀 SSD (Fast)',
    'opencv': '💨 OpenCV (Fastest, Less Accurate)'
}


def initialize_session_state():
    """Initialize session state variables."""
    defaults = {
        'video_path': None,
        'first_frame': None,
        'detected_faces': [],
        'selected_face_indices': [],
        'processing_complete': False,
        'multi_face_results': {},
        'coherence_results': None,
        'step': 'upload',  # upload -> select_faces -> process -> results
        'detector_backend': 'retinaface',  # Default to most accurate
        'audio_results': None,  # Audio emotion analysis results
        'audio_analysis_complete': False,
        'analyze_audio': True  # Whether to analyze audio
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def save_uploaded_video(uploaded_file) -> str:
    """Save uploaded video to disk and return path."""
    videos_dir = Path("videos")
    videos_dir.mkdir(exist_ok=True)
    video_path = videos_dir / uploaded_file.name
    with open(video_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return str(video_path)


def extract_first_frame(video_path: str) -> Optional[np.ndarray]:
    """Extract the first frame from video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def detect_all_faces(frame: np.ndarray, backend: str = 'retinaface') -> List[Dict]:
    """Detect all faces in a frame using specified backend."""
    logger.info(f"Detecting faces with backend: {backend}")
    detector = FaceDetector(detector_backend=backend, enforce_detection=False)
    faces = detector.detect_faces(frame)
    logger.info(f"Detected {len(faces)} faces")
    return faces


def draw_face_boxes(frame: np.ndarray, faces: List[Dict], 
                   selected_indices: List[int] = None) -> np.ndarray:
    """Draw numbered boxes around detected faces."""
    annotated = frame.copy()
    
    for i, face in enumerate(faces):
        fa = face.get('facial_area', {})
        if not fa:
            continue
        
        x, y, w, h = fa['x'], fa['y'], fa['w'], fa['h']
        
        # Determine color and thickness based on selection
        if selected_indices and i in selected_indices:
            color = FACE_COLORS[selected_indices.index(i) % len(FACE_COLORS)]
            thickness = 4
        else:
            color = (200, 200, 200)  # Gray for unselected
            thickness = 2
        
        # Draw rectangle
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
        
        # Draw face number label
        label = f"Face {i + 1}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(annotated, (x, y - 25), (x + label_size[0] + 10, y), color, -1)
        cv2.putText(annotated, label, (x + 5, y - 7), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return annotated


def extract_face_thumbnail(frame: np.ndarray, facial_area: Dict, 
                          size: int = 150) -> np.ndarray:
    """Extract and resize face thumbnail."""
    x, y, w, h = facial_area['x'], facial_area['y'], facial_area['w'], facial_area['h']
    
    # Add some padding
    pad = int(min(w, h) * 0.2)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame.shape[1], x + w + pad)
    y2 = min(frame.shape[0], y + h + pad)
    
    face_crop = frame[y1:y2, x1:x2]
    
    # Resize to consistent size
    face_resized = cv2.resize(face_crop, (size, size))
    return face_resized


def process_single_face(video_path: str, face_id: str, reference_frame: np.ndarray,
                       facial_area: Dict, progress_callback=None) -> Dict:
    """
    Process video for a single selected face.
    
    Returns:
        Dictionary with emotion_data and timeline for this face
    """
    # Initialize components
    face_tracker = FaceTracker(distance_threshold=0.6)
    emotion_analyzer = EmotionAnalyzer(confidence_threshold=0.3)
    timeline_builder = TimelineBuilder(smoothing_window_seconds=3, min_segment_duration=1)
    video_processor = VideoProcessor(sample_fps=2)
    face_detector = FaceDetector(detector_backend='opencv', enforce_detection=False)
    
    # Get video info
    video_info = video_processor.get_video_info(video_path)
    
    # Set reference encoding
    success = face_tracker.set_reference_encoding(reference_frame, facial_area)
    if not success:
        logger.error(f"Failed to set reference encoding for {face_id}")
        return None
    
    emotion_data = []
    
    def frame_callback(frame, frame_number, timestamp):
        # Detect faces
        faces = face_detector.detect_faces(frame)
        if not faces:
            return None
        
        # Track this specific face
        matched_face = face_tracker.track_in_frame(frame, faces)
        if not matched_face:
            return None
        
        # Analyze emotion
        emotion_result = emotion_analyzer.analyze_face(frame, matched_face['facial_area'])
        if not emotion_result:
            return None
        
        return {
            'timestamp': timestamp,
            'emotion': emotion_result['dominant_emotion'],
            'confidence': emotion_result['confidence'],
            'frame_number': frame_number
        }
    
    # Process video
    emotion_data = video_processor.process_video(video_path, frame_callback=frame_callback)
    
    if not emotion_data:
        return {
            'face_id': face_id,
            'emotion_data': [],
            'segments': [],
            'timeline': {'total_segments': 0, 'segments': []}
        }
    
    # Build timeline
    smoothed_data = timeline_builder.smooth_emotions(emotion_data, video_processor.sample_fps)
    segments = timeline_builder.create_segments(smoothed_data)
    timeline_dict = timeline_builder.export_to_dict(segments)
    
    return {
        'face_id': face_id,
        'emotion_data': emotion_data,
        'segments': segments,
        'timeline': timeline_dict
    }


def process_multiple_faces(video_path: str, first_frame: np.ndarray,
                          selected_faces: List[Dict], progress_bar, status_text) -> Dict:
    """
    Process video for multiple selected faces.
    
    Returns:
        Dictionary mapping face_id to results
    """
    results = {}
    total_faces = len(selected_faces)
    
    for i, face_info in enumerate(selected_faces):
        face_id = face_info['id']
        facial_area = face_info['facial_area']
        
        status_text.text(f"Processing Face {i + 1}/{total_faces}: {face_id}...")
        progress_bar.progress((i / total_faces) * 0.9)
        
        face_result = process_single_face(
            video_path, face_id, first_frame, facial_area
        )
        
        if face_result:
            results[face_id] = face_result
        
        logger.info(f"Completed processing for {face_id}: {len(face_result['emotion_data']) if face_result else 0} detections")
    
    progress_bar.progress(1.0)
    status_text.text("Processing complete!")
    
    return results


def create_multi_timeline_chart(multi_face_results: Dict) -> go.Figure:
    """Create stacked timeline chart for multiple faces."""
    fig = make_subplots(
        rows=len(multi_face_results), 
        cols=1,
        shared_xaxes=True,
        subplot_titles=[f"Timeline: {face_id}" for face_id in multi_face_results.keys()],
        vertical_spacing=0.1
    )
    
    for row_idx, (face_id, results) in enumerate(multi_face_results.items(), 1):
        segments = results.get('segments', [])
        
        for seg in segments:
            start = seg.get('start_seconds', seg.get('start_time', 0))
            end = seg.get('end_seconds', seg.get('end_time', 0))
            duration = end - start
            emotion = seg['emotion']
            confidence = seg.get('confidence', seg.get('avg_confidence', 0))
            
            fig.add_trace(
                go.Bar(
                    x=[duration],
                    y=[emotion.capitalize()],
                    orientation='h',
                    name=f"{face_id}: {emotion}",
                    marker=dict(color=EMOTION_COLORS.get(emotion.lower(), '#FFFFFF')),
                    hovertemplate=f"<b>{face_id}</b><br>" +
                                 f"{emotion.capitalize()}<br>" +
                                 f"Start: {start:.1f}s<br>" +
                                 f"End: {end:.1f}s<br>" +
                                 f"Confidence: {confidence:.2f}<extra></extra>",
                    showlegend=False,
                    base=start
                ),
                row=row_idx, col=1
            )
    
    fig.update_layout(
        height=200 * len(multi_face_results),
        title="Multi-Face Emotion Timelines",
        barmode='overlay'
    )
    
    fig.update_xaxes(title_text="Time (seconds)", row=len(multi_face_results), col=1)
    
    return fig


def create_coherence_chart(coherence_results: Dict) -> go.Figure:
    """Create coherence visualization chart."""
    temporal_coherence = coherence_results.get('temporal_coherence', [])
    
    if not temporal_coherence:
        return None
    
    timestamps = [t['timestamp'] for t in temporal_coherence]
    coherence_values = [t['coherence'] * 100 for t in temporal_coherence]
    exact_matches = [100 if t['exact_match'] else 0 for t in temporal_coherence]
    
    fig = go.Figure()
    
    # Coherence line
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=coherence_values,
        mode='lines+markers',
        name='Emotion Similarity',
        line=dict(color='blue', width=2),
        hovertemplate="Time: %{x:.1f}s<br>Similarity: %{y:.1f}%<extra></extra>"
    ))
    
    # Exact match markers
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=exact_matches,
        mode='markers',
        name='Exact Match',
        marker=dict(color='green', size=10, symbol='star'),
        hovertemplate="Time: %{x:.1f}s<br>Exact Match: %{y:.0f}%<extra></extra>"
    ))
    
    fig.update_layout(
        title="Emotion Coherence Over Time",
        xaxis_title="Time (seconds)",
        yaxis_title="Coherence (%)",
        yaxis=dict(range=[0, 105]),
        height=300
    )
    
    return fig


def main():
    """Main Streamlit application with multi-face support."""
    initialize_session_state()
    
    # Header
    st.title("🎭 Multi-Face Emotion Analysis System")
    st.markdown("*Select multiple faces to track and compare their emotions*")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Face Detector Selection
        st.subheader("🔍 Face Detector")
        selected_backend = st.selectbox(
            "Choose detector backend:",
            options=list(DETECTOR_BACKENDS.keys()),
            format_func=lambda x: DETECTOR_BACKENDS[x],
            index=list(DETECTOR_BACKENDS.keys()).index(st.session_state.detector_backend),
            help="RetinaFace is most accurate but slower. OpenCV is fastest but may miss faces."
        )
        st.session_state.detector_backend = selected_backend
        
        st.markdown("---")
        
        # Audio Analysis Option
        st.subheader("🎵 Audio Analysis")
        st.session_state.analyze_audio = st.checkbox(
            "Enable Audio Emotion Analysis",
            value=st.session_state.analyze_audio,
            help="Analyze speech and music emotions from the video's audio track"
        )
        
        st.markdown("---")
        
        st.info(
            "**Features:**\n"
            "- Manual face selection\n"
            "- Multiple face tracking\n"
            "- Emotion coherence analysis\n"
            "- 🆕 Audio emotion analysis\n"
            "- Cross-validation metrics"
        )
        
        st.markdown("---")
        
        if st.button("🔄 Reset & Start Over"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            initialize_session_state()
            st.rerun()
    
    # Main workflow tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📤 1. Upload Video", 
        "👤 2. Select Faces", 
        "📊 3. Results", 
        "🎯 4. Coherence Analysis",
        "🎵 5. Audio Analysis"
    ])
    
    # ===== TAB 1: UPLOAD VIDEO =====
    with tab1:
        st.header("Step 1: Upload Video")
        
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv', 'webm'],
            help="Upload a video to analyze"
        )
        
        if uploaded_file is not None:
            video_path = save_uploaded_video(uploaded_file)
            st.session_state.video_path = video_path
            
            st.success(f"✅ Video uploaded: {uploaded_file.name}")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Check if video format is browser-compatible
                video_ext = Path(video_path).suffix.lower()
                browser_compatible = video_ext in ['.mp4', '.webm']
                
                if browser_compatible:
                    st.video(video_path)
                else:
                    # Show first frame as preview for non-compatible formats
                    st.warning(f"⚠️ {video_ext} format cannot be previewed in browser. Showing first frame instead.")
                    preview_frame = extract_first_frame(video_path)
                    if preview_frame is not None:
                        st.image(
                            cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB),
                            caption="First Frame Preview",
                            use_container_width=True
                        )
                    else:
                        st.error("Could not extract preview frame")
            
            with col2:
                st.subheader("Video Info")
                video_processor = VideoProcessor()
                info = video_processor.get_video_info(video_path)
                st.metric("Duration", f"{info['duration_seconds']:.2f}s")
                st.metric("Resolution", f"{info['width']}x{info['height']}")
                st.metric("FPS", f"{info['fps']:.2f}")
            
            # Show selected detector
            st.info(f"🔍 Using **{DETECTOR_BACKENDS[st.session_state.detector_backend]}** for face detection")
            
            # Extract first frame and detect faces
            if st.button("📷 Extract First Frame & Detect Faces", type="primary"):
                backend = st.session_state.detector_backend
                with st.spinner(f"Detecting faces with {backend}... (this may take a moment for RetinaFace)"):
                    first_frame = extract_first_frame(video_path)
                    if first_frame is not None:
                        st.session_state.first_frame = first_frame
                        faces = detect_all_faces(first_frame, backend=backend)
                        st.session_state.detected_faces = faces
                        st.session_state.step = 'select_faces'
                        st.success(f"✅ Detected {len(faces)} faces! Go to 'Select Faces' tab.")
                        st.rerun()
                    else:
                        st.error("Failed to extract first frame!")
    
    # ===== TAB 2: SELECT FACES =====
    with tab2:
        st.header("Step 2: Select Faces to Analyze")
        
        if st.session_state.first_frame is None:
            st.info("👆 Please upload a video and detect faces first (Tab 1)")
        else:
            first_frame = st.session_state.first_frame
            faces = st.session_state.detected_faces
            
            if not faces:
                st.warning("No faces detected in the first frame. Try a different video or frame.")
            else:
                st.write(f"**{len(faces)} faces detected.** Select which faces to analyze:")
                
                # Display annotated frame
                annotated_frame = draw_face_boxes(
                    first_frame, faces, 
                    st.session_state.selected_face_indices
                )
                st.image(
                    cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                    caption="First Frame with Detected Faces",
                    use_container_width=True
                )
                
                st.markdown("---")
                st.subheader("Select Faces to Track")
                
                # Face selection with thumbnails
                cols = st.columns(min(len(faces), 4))
                
                for i, face in enumerate(faces):
                    fa = face.get('facial_area', {})
                    if not fa:
                        continue
                    
                    col_idx = i % len(cols)
                    
                    with cols[col_idx]:
                        # Extract thumbnail
                        thumbnail = extract_face_thumbnail(first_frame, fa)
                        st.image(
                            cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB),
                            caption=f"Face {i + 1}",
                            width=150
                        )
                        
                        # Selection checkbox
                        is_selected = st.checkbox(
                            f"Select Face {i + 1}",
                            key=f"face_select_{i}",
                            value=i in st.session_state.selected_face_indices
                        )
                        
                        # Update selection
                        if is_selected and i not in st.session_state.selected_face_indices:
                            st.session_state.selected_face_indices.append(i)
                        elif not is_selected and i in st.session_state.selected_face_indices:
                            st.session_state.selected_face_indices.remove(i)
                
                st.markdown("---")
                
                # Selection summary
                selected_count = len(st.session_state.selected_face_indices)
                if selected_count > 0:
                    st.success(f"✅ {selected_count} face(s) selected for analysis")
                    
                    # Process button
                    if st.button("🚀 Start Multi-Face Analysis", type="primary", use_container_width=True):
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        # Prepare selected faces
                        selected_faces = []
                        for idx in st.session_state.selected_face_indices:
                            selected_faces.append({
                                'id': f"Person_{idx + 1}",
                                'facial_area': faces[idx]['facial_area'],
                                'index': idx
                            })
                        
                        with st.spinner("Processing video for all selected faces..."):
                            multi_results = process_multiple_faces(
                                st.session_state.video_path,
                                first_frame,
                                selected_faces,
                                progress_bar,
                                status_text
                            )
                            
                            st.session_state.multi_face_results = multi_results
                            
                            # Calculate coherence if multiple faces
                            if len(multi_results) >= 2:
                                coherence_analyzer = CoherenceAnalyzer()
                                emotion_data_by_face = {
                                    face_id: results['emotion_data']
                                    for face_id, results in multi_results.items()
                                }
                                coherence = coherence_analyzer.analyze_coherence(emotion_data_by_face)
                                st.session_state.coherence_results = coherence
                            
                            st.session_state.processing_complete = True
                            st.success("✅ Processing complete! Check Results and Coherence tabs.")
                            st.balloons()
                else:
                    st.warning("⚠️ Please select at least one face to analyze")
    
    # ===== TAB 3: RESULTS =====
    with tab3:
        st.header("Step 3: Analysis Results")
        
        if not st.session_state.processing_complete:
            st.info("👆 Please select faces and run analysis first (Tab 2)")
        else:
            multi_results = st.session_state.multi_face_results
            
            if not multi_results:
                st.warning("No results available")
            else:
                # Summary metrics
                st.subheader("Summary")
                cols = st.columns(len(multi_results))
                
                for i, (face_id, results) in enumerate(multi_results.items()):
                    with cols[i]:
                        st.metric(
                            label=face_id,
                            value=f"{len(results['emotion_data'])} detections",
                            delta=f"{results['timeline']['total_segments']} segments"
                        )
                
                st.markdown("---")
                
                # Multi-timeline chart
                st.subheader("Emotion Timelines")
                timeline_chart = create_multi_timeline_chart(multi_results)
                st.plotly_chart(timeline_chart, use_container_width=True)
                
                st.markdown("---")
                
                # Individual face details
                st.subheader("Detailed Results by Face")
                
                for face_id, results in multi_results.items():
                    with st.expander(f"📊 {face_id} Details", expanded=False):
                        segments = results.get('segments', [])
                        
                        if segments:
                            # Timeline text report
                            timeline_builder = TimelineBuilder()
                            report = timeline_builder.generate_timeline_report(segments)
                            st.text(report)
                            
                            # Emotion distribution
                            emotion_counts = {}
                            for seg in segments:
                                emotion = seg['emotion']
                                duration = seg.get('duration_seconds', seg.get('duration', 0))
                                emotion_counts[emotion] = emotion_counts.get(emotion, 0) + duration
                            
                            if emotion_counts:
                                fig = px.pie(
                                    values=list(emotion_counts.values()),
                                    names=[e.capitalize() for e in emotion_counts.keys()],
                                    title=f"{face_id} Emotion Distribution"
                                )
                                st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.warning(f"No emotion segments detected for {face_id}")
    
    # ===== TAB 4: COHERENCE ANALYSIS =====
    with tab4:
        st.header("Step 4: Coherence & Accuracy Analysis")
        
        if not st.session_state.processing_complete:
            st.info("👆 Please complete the analysis first (Tab 2)")
        elif len(st.session_state.multi_face_results) < 2:
            st.info("ℹ️ Coherence analysis requires at least 2 faces. Select more faces to compare.")
        else:
            coherence = st.session_state.coherence_results
            
            if not coherence:
                st.warning("Coherence results not available")
            else:
                # Main coherence score
                st.markdown("### Overall Coherence Score")
                
                score = coherence['overall_coherence_score']
                col1, col2, col3 = st.columns([1, 2, 1])
                
                with col2:
                    # Gauge-style display
                    if score >= 80:
                        color = "green"
                        emoji = "🎯"
                    elif score >= 60:
                        color = "blue"
                        emoji = "✅"
                    elif score >= 40:
                        color = "orange"
                        emoji = "⚠️"
                    else:
                        color = "red"
                        emoji = "❌"
                    
                    st.markdown(
                        f"<h1 style='text-align: center; color: {color};'>"
                        f"{emoji} {score:.1f}%</h1>",
                        unsafe_allow_html=True
                    )
                
                st.markdown("---")
                
                # Interpretation
                st.markdown("### Interpretation")
                st.markdown(coherence['interpretation'])
                
                st.markdown("---")
                
                # Detailed metrics
                st.markdown("### Detailed Metrics")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Exact Agreement",
                        f"{coherence['exact_agreement_rate']*100:.1f}%",
                        help="Percentage of time all faces showed the exact same emotion"
                    )
                
                with col2:
                    st.metric(
                        "Similarity Score",
                        f"{coherence['similarity_score']*100:.1f}%",
                        help="Average emotional similarity between faces"
                    )
                
                with col3:
                    st.metric(
                        "Aligned Timestamps",
                        coherence.get('aligned_timestamps_count', 'N/A'),
                        help="Number of timestamps where all faces were detected"
                    )
                
                st.markdown("---")
                
                # Pairwise agreement
                st.markdown("### Pairwise Agreement")
                pairwise = coherence.get('pairwise_agreement', {})
                
                if pairwise:
                    for pair, rate in pairwise.items():
                        st.progress(rate, text=f"{pair}: {rate*100:.1f}%")
                
                st.markdown("---")
                
                # Temporal coherence chart
                st.markdown("### Coherence Over Time")
                coherence_chart = create_coherence_chart(coherence)
                if coherence_chart:
                    st.plotly_chart(coherence_chart, use_container_width=True)
                
                st.markdown("---")
                
                # Academic explanation
                with st.expander("📚 What does this mean for model accuracy?"):
                    st.markdown("""
                    ### Understanding Coherence as Accuracy Indicator
                    
                    **The Concept:**
                    When multiple people are in the same social context (like a birthday party, 
                    funeral, or watching a movie together), they often experience similar emotions. 
                    This is called "emotional synchrony" in psychology.
                    
                    **How It Validates the Model:**
                    - **High coherence (80%+)**: The model is likely detecting genuine emotions, 
                      as it recognizes that people in the same setting share similar emotional states.
                    - **Moderate coherence (50-80%)**: Some agreement suggests the model works, 
                      but individual variation is normal.
                    - **Low coherence (<50%)**: Could indicate model issues OR genuinely different 
                      emotional responses from different people.
                    
                    **Why This Matters:**
                    Traditional accuracy metrics require "ground truth" labels (which we don't have 
                    for emotions). Coherence analysis provides a **self-consistency check** - if the 
                    model agrees with itself across multiple people in the same scene, it's more 
                    likely to be accurate.
                    
                    **Limitations:**
                    - People CAN have different emotions in the same setting
                    - Works best for strong emotional contexts (celebrations, sad events)
                    - Not a replacement for labeled accuracy, but a useful proxy
                    """)
    
    # ===== TAB 5: AUDIO ANALYSIS =====
    with tab5:
        st.header("Step 5: Audio Emotion Analysis")
        st.markdown("*Analyze emotions from speech and music in the video's audio track*")
        
        if st.session_state.video_path is None:
            st.info("👆 Please upload a video first (Tab 1)")
        elif not st.session_state.analyze_audio:
            st.warning("⚠️ Audio analysis is disabled. Enable it in the sidebar settings.")
        else:
            video_path = st.session_state.video_path
            
            st.markdown("---")
            
            # Analysis options
            col1, col2 = st.columns(2)
            with col1:
                analyze_speech = st.checkbox("🗣️ Analyze Speech Emotions", value=True,
                                            help="Detect emotions from spoken dialogue")
            with col2:
                analyze_music = st.checkbox("🎵 Analyze Music Mood", value=True,
                                           help="Detect mood from background music")
            
            st.markdown("---")
            
            # Run audio analysis
            if st.button("🎧 Run Audio Analysis", type="primary", use_container_width=True):
                with st.spinner("Extracting and analyzing audio... (using state-of-the-art models)"):
                    try:
                        audio_analyzer = AudioEmotionAnalyzerV2()
                        audio_results = audio_analyzer.analyze_video_audio(
                            video_path,
                            analyze_speech=analyze_speech,
                            analyze_music=analyze_music
                        )
                        
                        st.session_state.audio_results = audio_results
                        st.session_state.audio_analysis_complete = True
                        
                        if audio_results['success']:
                            st.success("✅ Audio analysis complete!")
                        else:
                            st.warning(f"⚠️ {audio_results.get('error', 'Analysis completed with issues')}")
                    
                    except Exception as e:
                        st.error(f"❌ Audio analysis failed: {str(e)}")
                        logger.exception("Audio analysis error")
            
            # Display results
            if st.session_state.audio_analysis_complete and st.session_state.audio_results:
                audio_results = st.session_state.audio_results
                
                if not audio_results.get('success'):
                    st.error(f"Analysis failed: {audio_results.get('error', 'Unknown error')}")
                else:
                    st.markdown("---")
                    
                    # Audio info
                    if audio_results.get('audio_info'):
                        info = audio_results['audio_info']
                        st.subheader("📋 Audio Information")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Duration", f"{info.get('duration_seconds', 0):.1f}s")
                        with col2:
                            st.metric("Sample Rate", f"{info.get('sample_rate', 0)} Hz")
                        with col3:
                            st.metric("Channels", f"{info.get('channels', 1)}")
                        with col4:
                            st.metric("Size", f"{info.get('file_size_mb', 0):.1f} MB")
                    
                    # Overall Summary
                    overall = audio_results.get('overall_summary', {})
                    if overall and overall.get('has_audio'):
                        st.markdown("---")
                        st.subheader("📊 Overall Audio Summary")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Dominant Emotion", overall.get('dominant_emotion', 'N/A').upper())
                        with col2:
                            st.metric("Avg Confidence", f"{overall.get('average_confidence', 0):.1%}")
                        with col3:
                            st.metric("Total Segments", overall.get('total_segments', 0))
                        with col4:
                            agreement = overall.get('modality_agreement_rate')
                            if agreement is not None:
                                st.metric("Speech/Music Agreement", f"{agreement:.1%}")
                            else:
                                st.metric("Total Duration", f"{overall.get('total_duration', 0):.1f}s")
                    
                    st.markdown("---")
                    
                    # Speech emotion results
                    if audio_results.get('speech_emotions'):
                        st.subheader("🗣️ Speech Emotion Analysis")
                        
                        speech_summary = audio_results.get('speech_summary', {})
                        if speech_summary:
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                dominant = speech_summary.get('dominant_emotion', 'N/A')
                                st.metric("Dominant Emotion", dominant.upper())
                            with col2:
                                st.metric("Detections", speech_summary.get('total_detections', 0))
                            with col3:
                                conf = speech_summary.get('average_confidence', 0)
                                st.metric("Avg Confidence", f"{conf:.1%}")
                        
                        # Speech emotion distribution
                        if speech_summary.get('emotion_distribution'):
                            dist = speech_summary['emotion_distribution']
                            fig = px.pie(
                                values=list(dist.values()),
                                names=[e.capitalize() for e in dist.keys()],
                                title="Speech Emotion Distribution",
                                color_discrete_map={e.capitalize(): EMOTION_COLORS.get(e, '#808080') 
                                                   for e in dist.keys()}
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Speech emotion timeline
                        speech_data = audio_results['speech_emotions']
                        if speech_data:
                            fig = go.Figure()
                            timestamps = [d['timestamp'] for d in speech_data]
                            emotions = [d['emotion'] for d in speech_data]
                            confidences = [d['confidence'] for d in speech_data]
                            
                            fig.add_trace(go.Scatter(
                                x=timestamps,
                                y=emotions,
                                mode='markers+lines',
                                marker=dict(
                                    size=10,
                                    color=confidences,
                                    colorscale='Viridis',
                                    showscale=True,
                                    colorbar=dict(title="Confidence")
                                ),
                                name='Speech Emotion'
                            ))
                            
                            fig.update_layout(
                                title="Speech Emotions Over Time",
                                xaxis_title="Time (seconds)",
                                yaxis_title="Emotion",
                                height=300
                            )
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No speech detected in the audio.")
                    
                    st.markdown("---")
                    
                    # Music mood results
                    if audio_results.get('music_moods'):
                        st.subheader("🎵 Music Mood Analysis")
                        
                        music_summary = audio_results.get('music_summary', {})
                        if music_summary:
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Dominant Mood", music_summary.get('dominant_mood', 'N/A').upper())
                            with col2:
                                st.metric("Mapped Emotion", music_summary.get('dominant_emotion', 'N/A').capitalize())
                            with col3:
                                st.metric("Avg Arousal", f"{music_summary.get('average_arousal', 0.5):.2f}")
                            with col4:
                                st.metric("Avg Valence", f"{music_summary.get('average_valence', 0.5):.2f}")
                        
                        # Music mood chart (Arousal-Valence)
                        music_data = audio_results['music_moods']
                        if music_data:
                            timestamps = [d['timestamp'] for d in music_data]
                            arousals = [d.get('arousal', 0.5) for d in music_data]
                            valences = [d.get('valence', 0.5) for d in music_data]
                            moods = [d.get('mood', 'unknown') for d in music_data]
                            
                            fig = make_subplots(rows=2, cols=1, 
                                              subplot_titles=("Arousal Over Time", "Valence Over Time"),
                                              vertical_spacing=0.15)
                            
                            fig.add_trace(
                                go.Scatter(x=timestamps, y=arousals, mode='lines+markers',
                                          name='Arousal', line=dict(color='red')),
                                row=1, col=1
                            )
                            fig.add_trace(
                                go.Scatter(x=timestamps, y=valences, mode='lines+markers',
                                          name='Valence', line=dict(color='blue')),
                                row=2, col=1
                            )
                            
                            fig.update_layout(height=400, title="Music Mood Dimensions")
                            fig.update_yaxes(range=[0, 1], row=1, col=1)
                            fig.update_yaxes(range=[0, 1], row=2, col=1)
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Mood distribution
                            if music_summary.get('mood_distribution'):
                                dist = music_summary['mood_distribution']
                                fig = px.bar(
                                    x=list(dist.keys()),
                                    y=list(dist.values()),
                                    title="Music Mood Distribution",
                                    labels={'x': 'Mood', 'y': 'Count'}
                                )
                                st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No music mood data available.")
                    
                    st.markdown("---")
                    
                    # Combined timeline
                    if audio_results.get('combined_timeline'):
                        st.subheader("🎯 Combined Audio Timeline")
                        
                        combined = audio_results['combined_timeline']
                        
                        # Create DataFrame for display
                        df_data = []
                        for entry in combined:
                            df_data.append({
                                'Time (s)': f"{entry['timestamp']:.1f}",
                                'End (s)': f"{entry.get('end_time', entry['timestamp'] + 0.5):.1f}",
                                'Emotion': entry.get('emotion', 'neutral').capitalize(),
                                'Source': entry.get('primary_source', 'unknown').capitalize(),
                                'Confidence': f"{entry.get('confidence', 0):.1%}",
                                'Mood': entry.get('mood', 'N/A') or 'N/A'
                            })
                        
                        df = pd.DataFrame(df_data)
                        st.dataframe(df, use_container_width=True, height=300)
                        
                        # Show emotion timeline visualization
                        if combined:
                            fig = go.Figure()
                            
                            timestamps = [e['timestamp'] for e in combined]
                            emotions = [e.get('emotion', 'neutral') for e in combined]
                            confidences = [e.get('confidence', 0.5) for e in combined]
                            sources = [e.get('primary_source', 'unknown') for e in combined]
                            
                            # Color by source
                            colors = ['#FF6B6B' if s == 'speech' else '#4ECDC4' for s in sources]
                            
                            fig.add_trace(go.Scatter(
                                x=timestamps,
                                y=emotions,
                                mode='markers+lines',
                                marker=dict(
                                    size=12,
                                    color=colors,
                                    line=dict(width=1, color='white')
                                ),
                                text=[f"Source: {s}<br>Confidence: {c:.1%}" 
                                      for s, c in zip(sources, confidences)],
                                hoverinfo='text+x+y',
                                name='Combined Timeline'
                            ))
                            
                            fig.update_layout(
                                title="Combined Audio Emotion Timeline",
                                xaxis_title="Time (seconds)",
                                yaxis_title="Emotion",
                                height=350,
                                showlegend=False
                            )
                            
                            # Add legend for colors
                            fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers',
                                                    marker=dict(size=10, color='#FF6B6B'),
                                                    name='Speech'))
                            fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers',
                                                    marker=dict(size=10, color='#4ECDC4'),
                                                    name='Music'))
                            fig.update_layout(showlegend=True)
                            
                            st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Comparison with face emotions (if available)
                    if st.session_state.processing_complete and st.session_state.multi_face_results:
                        st.subheader("🔄 Face vs Audio Emotion Comparison")
                        
                        # Get first face's emotion data
                        first_face_id = list(st.session_state.multi_face_results.keys())[0]
                        face_emotions = st.session_state.multi_face_results[first_face_id]['emotion_data']
                        
                        if face_emotions and audio_results.get('combined_timeline'):
                            # Use V2 analyzer for comparison
                            audio_analyzer = AudioEmotionAnalyzerV2()
                            comparison = audio_analyzer.compare_with_face_emotions(
                                audio_results,
                                face_emotions
                            )
                            
                            if comparison.get('comparison_possible'):
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric(
                                        "Face-Audio Agreement Rate",
                                        f"{comparison['agreement_rate']:.1%}",
                                        help="How often face and audio emotions match"
                                    )
                                with col2:
                                    st.metric(
                                        "Comparison Points",
                                        comparison['total_comparisons'],
                                        help="Number of timestamps compared"
                                    )
                                
                                # Show interpretation
                                st.info(f"📊 {comparison.get('interpretation', '')}")
                            else:
                                st.warning(f"Cannot compare: {comparison.get('reason', 'Unknown error')}")
                    
                    # Explanation
                    with st.expander("📚 About Audio Emotion Analysis"):
                        st.markdown("""
                        ### How Audio Emotion Analysis Works
                        
                        **🗣️ Speech Emotion Recognition:**
                        - Analyzes the tone, pitch, and energy of spoken voice
                        - Uses a pre-trained neural network model
                        - Detects emotions like: happy, sad, angry, fear, neutral
                        - Most accurate when there's clear speech in the video
                        
                        **🎵 Music Mood Analysis:**
                        - Extracts acoustic features: tempo, energy, brightness
                        - Estimates arousal (energy level) and valence (positive/negative)
                        - Maps to mood categories: energetic, calm, sad, happy, tense
                        - Based on music psychology research
                        
                        **Why This Matters:**
                        - **No faces visible?** Audio can still detect emotional context
                        - **Cross-validation:** When face and audio agree, we're more confident
                        - **Richer analysis:** Music often reflects the intended emotion of a scene
                        
                        **Limitations:**
                        - Speech analysis needs clear dialogue (not just background noise)
                        - Music mood is subjective and varies by culture
                        - Audio emotions may not match individual face emotions
                        """)


if __name__ == "__main__":
    main()

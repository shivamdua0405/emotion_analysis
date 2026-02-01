"""
Streamlit UI for Video Emotion Analysis System.
Provides interface for video upload, processing, and emotion timeline visualization.
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import json
import sys
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.detection.character_selector import CharacterSelector
from src.tracking.face_tracker import FaceTracker
from src.emotion.emotion_analyzer import EmotionAnalyzer
from src.emotion.timeline_builder import TimelineBuilder
from src.video.video_processor import VideoProcessor


# Page configuration
st.set_page_config(
    page_title="Emotion Analysis System",
    page_icon="🎭",
    layout="wide"
)


def initialize_session_state():
    """Initialize session state variables."""
    if 'processing_complete' not in st.session_state:
        st.session_state.processing_complete = False
    if 'timeline_data' not in st.session_state:
        st.session_state.timeline_data = None
    if 'video_path' not in st.session_state:
        st.session_state.video_path = None


def save_uploaded_video(uploaded_file) -> str:
    """Save uploaded video to disk and return path."""
    videos_dir = Path("videos")
    videos_dir.mkdir(exist_ok=True)
    
    video_path = videos_dir / uploaded_file.name
    
    with open(video_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return str(video_path)


def process_video_pipeline(video_path: str, progress_bar, status_text):
    """
    Main processing pipeline for video emotion analysis.
    
    Args:
        video_path: Path to video file
        progress_bar: Streamlit progress bar
        status_text: Streamlit status text element
        
    Returns:
        Dictionary containing timeline and results
    """
    results = {
        'emotion_data': [],
        'main_character': None,
        'video_info': None,
        'timeline': None
    }
    
    # Initialize components
    status_text.text("Initializing components...")
    progress_bar.progress(0.05)
    
    character_selector = CharacterSelector(detector_backend='opencv', scene_duration_seconds=10)
    face_tracker = FaceTracker(distance_threshold=0.6)
    emotion_analyzer = EmotionAnalyzer(confidence_threshold=0.3)
    timeline_builder = TimelineBuilder(smoothing_window_seconds=3, min_segment_duration=1)
    video_processor = VideoProcessor(sample_fps=2)
    
    # Step 1: Get video info
    status_text.text("Reading video information...")
    progress_bar.progress(0.1)
    video_info = video_processor.get_video_info(video_path)
    results['video_info'] = video_info
    
    # Step 2: Select main character
    status_text.text("Selecting main character from first scene...")
    progress_bar.progress(0.2)
    main_character = character_selector.select_main_character(video_path, sample_fps=2)
    
    if not main_character:
        st.error("Failed to detect main character in the first scene!")
        return None
    
    results['main_character'] = main_character
    
    # Step 3: Set reference encoding for tracking
    status_text.text("Setting up character tracking...")
    progress_bar.progress(0.25)
    success = face_tracker.set_reference_encoding(
        main_character['reference_frame'],
        main_character['facial_area']
    )
    
    if not success:
        st.error("Failed to create reference encoding for character tracking!")
        return None
    
    # Add additional reference encodings for better multi-angle tracking
    additional_refs = main_character.get('additional_references', [])
    for ref in additional_refs[1:6]:  # Add up to 5 more references
        face_tracker.add_reference_encoding(ref['frame'], ref['facial_area'])
    status_text.text(f"Character tracking initialized with {1 + min(5, len(additional_refs)-1)} reference angles...")
    
    # Step 4: Process full video
    status_text.text("Processing video frames...")
    
    from src.detection.face_detector import FaceDetector
    face_detector = FaceDetector(detector_backend='opencv', enforce_detection=False)
    
    emotion_data = []
    
    def frame_callback(frame, frame_number, timestamp):
        """Process each frame."""
        # Update progress
        progress = 0.25 + (0.65 * (frame_number / video_info['total_frames']))
        progress_bar.progress(min(progress, 0.9))
        
        # Detect faces in frame
        faces = face_detector.detect_faces(frame)
        
        if not faces:
            return None
        
        # Track main character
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
    emotion_data = video_processor.process_video(
        video_path,
        frame_callback=frame_callback
    )
    
    results['emotion_data'] = emotion_data
    
    # Debug output
    status_text.text(f"Detected emotions in {len(emotion_data)} frames...")
    
    # Step 5: Build timeline
    status_text.text("Building emotion timeline...")
    progress_bar.progress(0.95)
    
    if emotion_data:
        smoothed_data = timeline_builder.smooth_emotions(emotion_data, video_processor.sample_fps)
        segments = timeline_builder.create_segments(smoothed_data)
        timeline_dict = timeline_builder.export_to_dict(segments)
        
        results['timeline'] = timeline_dict
        results['segments'] = segments
        status_text.text(f"Generated {len(segments)} emotion segments")
    else:
        status_text.text("⚠️ No emotions detected - tracking may be too strict")
    
    progress_bar.progress(1.0)
    status_text.text("Processing complete!")
    
    return results


def create_emotion_timeline_chart(segments):
    """Create interactive emotion timeline visualization."""
    if not segments:
        return None
    
    # Prepare data for timeline
    timeline_data = []
    colors = {
        'happy': '#00FF00',
        'sad': '#0000FF',
        'angry': '#FF0000',
        'fear': '#800080',
        'surprise': '#FFFF00',
        'disgust': '#808000',
        'neutral': '#808080'
    }
    
    for seg in segments:
        # Handle both raw segments (start_time) and exported segments (start_seconds)
        start = seg.get('start_seconds', seg.get('start_time', 0))
        end = seg.get('end_seconds', seg.get('end_time', 0))
        duration = seg.get('duration_seconds', seg.get('duration', end - start))
        confidence = seg.get('confidence', seg.get('avg_confidence', 0))
        
        timeline_data.append({
            'Emotion': seg['emotion'].capitalize(),
            'Start': start,
            'End': end,
            'Duration': duration,
            'Confidence': confidence
        })
    
    df = pd.DataFrame(timeline_data)
    
    # Create Gantt-style chart
    fig = go.Figure()
    
    for _, row in df.iterrows():
        fig.add_trace(go.Bar(
            x=[row['Duration']],
            y=[row['Emotion']],
            orientation='h',
            name=row['Emotion'],
            marker=dict(color=colors.get(row['Emotion'].lower(), '#FFFFFF')),
            hovertemplate=f"<b>{row['Emotion']}</b><br>" +
                         f"Start: {row['Start']:.1f}s<br>" +
                         f"End: {row['End']:.1f}s<br>" +
                         f"Duration: {row['Duration']:.1f}s<br>" +
                         f"Confidence: {row['Confidence']:.2f}<extra></extra>",
            showlegend=False,
            base=row['Start']
        ))
    
    fig.update_layout(
        title="Emotion Timeline",
        xaxis_title="Time (seconds)",
        yaxis_title="Emotion",
        height=400,
        barmode='overlay'
    )
    
    return fig


def display_emotion_distribution(segments):
    """Display emotion distribution pie chart."""
    if not segments:
        return None
    
    emotion_durations = {}
    for seg in segments:
        emotion = seg['emotion'].capitalize()
        # Handle both raw segments (duration) and exported segments (duration_seconds)
        duration = seg.get('duration_seconds', seg.get('duration', 0))
        emotion_durations[emotion] = emotion_durations.get(emotion, 0) + duration
    
    df = pd.DataFrame(list(emotion_durations.items()), columns=['Emotion', 'Duration'])
    
    fig = px.pie(
        df,
        values='Duration',
        names='Emotion',
        title='Emotion Distribution',
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    
    return fig


def main():
    """Main Streamlit application."""
    initialize_session_state()
    
    # Header
    st.title("🎭 Video Emotion Analysis System")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        st.subheader("Processing Parameters")
        sample_fps = st.slider("Sampling FPS", 1, 5, 2, 
                              help="Frames per second to analyze (lower = faster)")
        smoothing_window = st.slider("Smoothing Window (seconds)", 1, 10, 3,
                                     help="Window for emotion smoothing")
        confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.3,
                                        help="Minimum confidence to report emotion")
        
        st.markdown("---")
        st.subheader("About")
        st.info(
            "This system analyzes emotions of a main character throughout a video. "
            "It detects the character in the first scene, tracks them, and provides "
            "a timeline of their emotional states."
        )
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["📤 Upload & Process", "📊 Results", "📥 Export"])
    
    with tab1:
        st.header("Upload Video")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video file to analyze"
        )
        
        if uploaded_file is not None:
            # Save video
            video_path = save_uploaded_video(uploaded_file)
            st.session_state.video_path = video_path
            
            st.success(f"✅ Video uploaded: {uploaded_file.name}")
            
            # Display video info
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.video(video_path)
            
            with col2:
                st.subheader("Video Information")
                video_processor = VideoProcessor()
                info = video_processor.get_video_info(video_path)
                
                st.metric("Duration", f"{info['duration_seconds']:.2f}s")
                st.metric("Resolution", f"{info['width']}x{info['height']}")
                st.metric("FPS", f"{info['fps']:.2f}")
                st.metric("Total Frames", f"{info['total_frames']:,}")
            
            # Process button
            st.markdown("---")
            if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                with st.spinner("Processing video..."):
                    results = process_video_pipeline(video_path, progress_bar, status_text)
                    
                    if results and results['timeline']:
                        st.session_state.processing_complete = True
                        st.session_state.timeline_data = results
                        st.success("✅ Processing complete! Check the Results tab.")
                        st.balloons()
    
    with tab2:
        st.header("Analysis Results")
        
        if st.session_state.processing_complete and st.session_state.timeline_data:
            results = st.session_state.timeline_data
            
            # Character selection visualization
            st.subheader("Main Character Selection")
            col1, col2 = st.columns([2, 1])
            
            with col1:
                char_selector = CharacterSelector()
                char_viz = char_selector.visualize_selection(results['main_character'])
                st.image(cv2.cvtColor(char_viz, cv2.COLOR_BGR2RGB), 
                        caption="Selected Main Character")
            
            with col2:
                st.metric("Selection Confidence", 
                         f"{results['main_character']['confidence']:.2f}")
                st.metric("Total Emotions Detected", 
                         len(results['emotion_data']))
                st.metric("Timeline Segments", 
                         results['timeline']['total_segments'])
            
            # Emotion timeline
            st.subheader("Emotion Timeline")
            timeline_chart = create_emotion_timeline_chart(results['segments'])
            if timeline_chart:
                st.plotly_chart(timeline_chart, use_container_width=True)
            
            # Emotion distribution
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Emotion Distribution")
                dist_chart = display_emotion_distribution(results['segments'])
                if dist_chart:
                    st.plotly_chart(dist_chart, use_container_width=True)
            
            with col2:
                st.subheader("Detailed Timeline")
                timeline_builder = TimelineBuilder()
                report = timeline_builder.generate_timeline_report(results['segments'])
                st.text(report)
        else:
            st.info("👆 Upload and process a video to see results")
    
    with tab3:
        st.header("Export Results")
        
        if st.session_state.processing_complete and st.session_state.timeline_data:
            results = st.session_state.timeline_data
            
            # Export options
            col1, col2 = st.columns(2)
            
            with col1:
                # JSON export
                st.subheader("📄 JSON Export")
                json_data = json.dumps(results['timeline'], indent=2)
                
                st.download_button(
                    label="Download JSON",
                    data=json_data,
                    file_name=f"emotion_timeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
                
                with st.expander("Preview JSON"):
                    st.json(results['timeline'])
            
            with col2:
                # CSV export
                st.subheader("📊 CSV Export")
                timeline_builder = TimelineBuilder()
                df = timeline_builder.export_to_dataframe(results['segments'])
                
                csv_data = df.to_csv(index=False)
                
                st.download_button(
                    label="Download CSV",
                    data=csv_data,
                    file_name=f"emotion_timeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
                with st.expander("Preview CSV"):
                    st.dataframe(df, use_container_width=True)
        else:
            st.info("👆 Process a video first to export results")


if __name__ == "__main__":
    main()

"""
Main pipeline orchestrator for video emotion analysis.
Can be used for command-line processing without the UI.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Optional

from src.detection.character_selector import CharacterSelector
from src.detection.face_detector import FaceDetector
from src.tracking.face_tracker import FaceTracker
from src.emotion.emotion_analyzer import EmotionAnalyzer
from src.emotion.timeline_builder import TimelineBuilder
from src.video.video_processor import VideoProcessor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EmotionAnalysisPipeline:
    """Main pipeline for video emotion analysis."""
    
    def __init__(
        self,
        detector_backend='opencv',
        sample_fps=2,
        distance_threshold=0.35,
        confidence_threshold=0.3,
        smoothing_window=3,
        min_segment_duration=1
    ):
        """
        Initialize the emotion analysis pipeline.
        
        Args:
            detector_backend: Face detection backend ('opencv', 'mtcnn', etc.)
            sample_fps: Frames per second to sample
            distance_threshold: Face matching threshold
            confidence_threshold: Minimum emotion confidence
            smoothing_window: Emotion smoothing window in seconds
            min_segment_duration: Minimum segment duration in seconds
        """
        self.character_selector = CharacterSelector(
            detector_backend=detector_backend,
            scene_duration_seconds=10
        )
        self.face_detector = FaceDetector(
            detector_backend=detector_backend,
            enforce_detection=False
        )
        self.face_tracker = FaceTracker(
            distance_threshold=0.6
        )
        self.emotion_analyzer = EmotionAnalyzer(
            confidence_threshold=confidence_threshold
        )
        self.timeline_builder = TimelineBuilder(
            smoothing_window_seconds=smoothing_window,
            min_segment_duration=min_segment_duration
        )
        self.video_processor = VideoProcessor(
            sample_fps=sample_fps
        )
        
        logger.info("Emotion Analysis Pipeline initialized")
    
    def process_video(self, video_path: str, output_dir: Optional[str] = None) -> Dict:
        """
        Process a video and generate emotion timeline.
        
        Args:
            video_path: Path to input video file
            output_dir: Optional directory to save results
            
        Returns:
            Dictionary containing all analysis results
        """
        logger.info(f"Processing video: {video_path}")
        
        # Step 1: Get video information
        logger.info("Step 1/5: Getting video information...")
        video_info = self.video_processor.get_video_info(video_path)
        
        # Step 2: Select main character
        logger.info("Step 2/5: Selecting main character from first scene...")
        main_character = self.character_selector.select_main_character(
            video_path,
            sample_fps=2
        )
        
        if not main_character:
            raise ValueError("Failed to detect main character in the first scene!")
        
        logger.info(f"Main character selected with confidence: {main_character['confidence']:.2f}")
        
        # Step 3: Set up character tracking
        logger.info("Step 3/5: Setting up character tracking...")
        success = self.face_tracker.set_reference_encoding(
            main_character['reference_frame'],
            main_character['facial_area']
        )
        
        if not success:
            raise ValueError("Failed to create reference encoding for character tracking!")
        
        # Add additional reference encodings for better multi-angle tracking
        additional_refs = main_character.get('additional_references', [])
        for ref in additional_refs[1:6]:  # Add up to 5 more references
            self.face_tracker.add_reference_encoding(ref['frame'], ref['facial_area'])
        logger.info(f"Tracking initialized with {1 + min(5, max(0, len(additional_refs)-1))} reference angles")
        
        # Step 4: Process full video
        logger.info("Step 4/5: Processing video frames for emotion analysis...")
        emotion_data = []
        
        def frame_callback(frame, frame_number, timestamp):
            """Process each sampled frame."""
            # Detect faces
            faces = self.face_detector.detect_faces(frame)
            
            if not faces:
                return None
            
            # Track main character
            matched_face = self.face_tracker.track_in_frame(frame, faces)
            
            if not matched_face:
                return None
            
            # Analyze emotion
            emotion_result = self.emotion_analyzer.analyze_face(
                frame,
                matched_face['facial_area']
            )
            
            if not emotion_result:
                return None
            
            return {
                'timestamp': timestamp,
                'emotion': emotion_result['dominant_emotion'],
                'confidence': emotion_result['confidence'],
                'frame_number': frame_number
            }
        
        emotion_data = self.video_processor.process_video(
            video_path,
            frame_callback=frame_callback
        )
        
        if not emotion_data:
            raise ValueError("No emotions detected in the video!")
        
        logger.info(f"Detected emotions in {len(emotion_data)} frames")
        
        # Step 5: Build emotion timeline
        logger.info("Step 5/5: Building emotion timeline...")
        smoothed_data = self.timeline_builder.smooth_emotions(
            emotion_data,
            self.video_processor.sample_fps
        )
        segments = self.timeline_builder.create_segments(smoothed_data)
        timeline_dict = self.timeline_builder.export_to_dict(segments)
        
        # Generate report
        report = self.timeline_builder.generate_timeline_report(segments)
        logger.info("\n" + report)
        
        # Compile results
        results = {
            'video_info': video_info,
            'main_character': {
                'confidence': main_character['confidence'],
                'frame_number': main_character['frame_number']
            },
            'emotion_data_count': len(emotion_data),
            'timeline': timeline_dict,
            'report': report
        }
        
        # Save results if output directory provided
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save JSON
            json_file = output_path / "emotion_timeline.json"
            with open(json_file, 'w') as f:
                json.dump(timeline_dict, f, indent=2)
            logger.info(f"Timeline saved to {json_file}")
            
            # Save report
            report_file = output_path / "emotion_report.txt"
            with open(report_file, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to {report_file}")
            
            # Save character visualization
            char_viz_path = output_path / "main_character.jpg"
            char_viz = self.character_selector.visualize_selection(
                main_character,
                str(char_viz_path)
            )
            logger.info(f"Character visualization saved to {char_viz_path}")
        
        logger.info("Processing complete!")
        return results


def main():
    """Command-line interface for the emotion analysis pipeline."""
    parser = argparse.ArgumentParser(
        description='Video Emotion Analysis System'
    )
    parser.add_argument(
        'video_path',
        type=str,
        help='Path to input video file'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/results',
        help='Directory to save results (default: data/results)'
    )
    parser.add_argument(
        '--sample-fps',
        type=int,
        default=2,
        help='Frames per second to sample (default: 2)'
    )
    parser.add_argument(
        '--detector',
        type=str,
        default='opencv',
        choices=['opencv', 'mtcnn', 'ssd', 'retinaface'],
        help='Face detection backend (default: opencv)'
    )
    parser.add_argument(
        '--distance-threshold',
        type=float,
        default=0.5,
        help='Face matching distance threshold (default: 0.5)'
    )
    parser.add_argument(
        '--confidence-threshold',
        type=float,
        default=0.3,
        help='Minimum emotion confidence (default: 0.3)'
    )
    parser.add_argument(
        '--smoothing-window',
        type=int,
        default=3,
        help='Emotion smoothing window in seconds (default: 3)'
    )
    
    args = parser.parse_args()
    
    # Validate video path
    video_path = Path(args.video_path)
    if not video_path.exists():
        logger.error(f"Video file not found: {video_path}")
        return
    
    # Initialize pipeline
    pipeline = EmotionAnalysisPipeline(
        detector_backend=args.detector,
        sample_fps=args.sample_fps,
        distance_threshold=args.distance_threshold,
        confidence_threshold=args.confidence_threshold,
        smoothing_window=args.smoothing_window
    )
    
    # Process video
    try:
        results = pipeline.process_video(
            str(video_path),
            output_dir=args.output_dir
        )
        logger.info(f"Results saved to {args.output_dir}")
    except Exception as e:
        logger.error(f"Error processing video: {e}", exc_info=True)


if __name__ == "__main__":
    main()

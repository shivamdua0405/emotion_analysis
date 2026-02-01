"""
Character selection module for identifying the main character from the first scene.
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import Counter
import logging
from .face_detector import FaceDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CharacterSelector:
    """Selects main character from the first scene of the video."""
    
    def __init__(self, detector_backend='opencv', scene_duration_seconds=10):
        """
        Initialize character selector.
        
        Args:
            detector_backend: Face detection backend
            scene_duration_seconds: Duration of first scene to analyze (default: 10s)
        """
        self.detector = FaceDetector(detector_backend=detector_backend, enforce_detection=False)
        self.scene_duration = scene_duration_seconds
        logger.info(f"CharacterSelector initialized - analyzing first {scene_duration_seconds} seconds")
    
    def select_main_character(self, video_path: str, sample_fps: int = 2) -> Optional[Dict]:
        """
        Analyze first scene and select main character.
        Selection strategy: Most frequently appearing largest face.
        
        Args:
            video_path: Path to video file
            sample_fps: Frames per second to sample (default: 2)
            
        Returns:
            Dictionary containing:
            - 'facial_area': Coordinates of main character's face
            - 'reference_frame': Frame where character was best detected
            - 'confidence': Selection confidence score
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return None
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate sampling parameters
        frame_interval = max(1, int(fps / sample_fps))
        max_frames_to_process = int(self.scene_duration * fps)
        
        logger.info(f"Video FPS: {fps}, sampling every {frame_interval} frames")
        logger.info(f"Processing first {self.scene_duration} seconds ({max_frames_to_process} frames)")
        
        # Storage for detected faces
        all_faces = []
        frame_count = 0
        
        while frame_count < max_frames_to_process:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Process only sampled frames
            if frame_count % frame_interval == 0:
                faces = self.detector.detect_faces(frame)
                
                if faces:
                    # Get largest face from this frame
                    largest_face = self.detector.get_largest_face(faces)
                    
                    if largest_face:
                        # Store face info with frame reference
                        all_faces.append({
                            'facial_area': largest_face['facial_area'],
                            'frame': frame.copy(),
                            'frame_number': frame_count,
                            'area': largest_face['facial_area']['w'] * largest_face['facial_area']['h']
                        })
                        logger.info(f"Frame {frame_count}: Detected face with area {all_faces[-1]['area']}")
            
            frame_count += 1
        
        cap.release()
        
        if not all_faces:
            logger.error("No faces detected in the first scene!")
            return None
        
        # Select the face with the largest average area (main character)
        # This assumes main character is typically larger/closer to camera
        best_face = max(all_faces, key=lambda f: f['area'])
        
        # Also collect additional reference frames for multi-angle tracking
        # Sort by area and get top N diverse frames
        sorted_faces = sorted(all_faces, key=lambda f: f['area'], reverse=True)
        reference_frames = []
        for face in sorted_faces[:10]:  # Top 10 largest faces
            reference_frames.append({
                'frame': face['frame'],
                'facial_area': face['facial_area']
            })
        
        logger.info(f"Selected main character from frame {best_face['frame_number']}")
        logger.info(f"Face area: {best_face['area']} pixels")
        logger.info(f"Total faces detected in scene: {len(all_faces)}")
        logger.info(f"Additional reference frames: {len(reference_frames)}")
        
        return {
            'facial_area': best_face['facial_area'],
            'reference_frame': best_face['frame'],
            'frame_number': best_face['frame_number'],
            'confidence': len(all_faces) / (max_frames_to_process / frame_interval),  # Appearance frequency
            'additional_references': reference_frames  # For multi-angle tracking
        }
    
    def visualize_selection(self, main_character: Dict, output_path: str = None) -> np.ndarray:
        """
        Visualize the selected main character.
        
        Args:
            main_character: Main character dictionary from select_main_character
            output_path: Optional path to save visualization
            
        Returns:
            Frame with bounding box around main character
        """
        frame = main_character['reference_frame'].copy()
        
        # Draw bounding box
        frame = self.detector.draw_face_box(
            frame,
            main_character['facial_area'],
            label="Main Character",
            color=(0, 255, 0)
        )
        
        # Add info text
        info_text = f"Confidence: {main_character['confidence']:.2f}"
        cv2.putText(
            frame, info_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
        
        if output_path:
            cv2.imwrite(output_path, frame)
            logger.info(f"Saved character visualization to {output_path}")
        
        return frame

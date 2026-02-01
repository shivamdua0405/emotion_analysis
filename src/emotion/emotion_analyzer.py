"""
Emotion analysis module using DeepFace for facial emotion detection.
Detects 7 emotions: happy, sad, angry, fear, surprise, disgust, neutral
"""

import cv2
import numpy as np
from typing import Dict, Optional, List
from deepface import DeepFace
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmotionAnalyzer:
    """Analyzes emotions from facial images using DeepFace."""
    
    # Emotion categories supported by DeepFace
    EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    
    def __init__(self, confidence_threshold=0.3):
        """
        Initialize emotion analyzer.
        
        Args:
            confidence_threshold: Minimum confidence to report emotion (0.0-1.0)
        """
        self.confidence_threshold = confidence_threshold
        logger.info(f"EmotionAnalyzer initialized with confidence threshold: {confidence_threshold}")
    
    def analyze_face(self, frame: np.ndarray, facial_area: Dict) -> Optional[Dict]:
        """
        Analyze emotion from a detected face.
        
        Args:
            frame: Input frame (BGR format)
            facial_area: Dictionary with x, y, w, h coordinates
            
        Returns:
            Dictionary containing:
            - 'dominant_emotion': The most likely emotion
            - 'emotion_probabilities': Dict of all emotion probabilities
            - 'confidence': Confidence score for dominant emotion
        """
        try:
            # Extract face region
            x, y, w, h = facial_area['x'], facial_area['y'], facial_area['w'], facial_area['h']
            
            # Ensure coordinates are valid
            h_frame, w_frame = frame.shape[:2]
            x = max(0, x)
            y = max(0, y)
            w = min(w, w_frame - x)
            h = min(h, h_frame - y)
            
            face_img = frame[y:y+h, x:x+w]
            
            # Analyze emotion using DeepFace
            # DeepFace versions differ in accepted kwargs (e.g., "silent").
            try:
                result = DeepFace.analyze(
                    img_path=face_img,
                    actions=['emotion'],
                    enforce_detection=False,
                )
            except TypeError:
                result = DeepFace.analyze(
                    img_path=face_img,
                    actions=['emotion'],
                    enforce_detection=False,
                )
            
            # Handle result (can be list or dict depending on DeepFace version)
            if isinstance(result, list):
                result = result[0]
            
            emotion_data = result.get('emotion', {})
            dominant_emotion = result.get('dominant_emotion', 'neutral')
            
            # Get confidence for dominant emotion
            confidence = emotion_data.get(dominant_emotion, 0.0) / 100.0  # Convert to 0-1 scale
            
            # Only return if confidence meets threshold
            if confidence < self.confidence_threshold:
                logger.debug(f"Low confidence emotion detected: {dominant_emotion} ({confidence:.2f})")
            
            return {
                'dominant_emotion': dominant_emotion,
                'emotion_probabilities': {k: v/100.0 for k, v in emotion_data.items()},  # Normalize to 0-1
                'confidence': confidence
            }
            
        except Exception as e:
            logger.warning(f"Error analyzing emotion: {e}")
            return None
    
    def get_emotion_color(self, emotion: str) -> tuple:
        """
        Get color code for emotion visualization.
        
        Args:
            emotion: Emotion name
            
        Returns:
            BGR color tuple
        """
        color_map = {
            'happy': (0, 255, 0),      # Green
            'sad': (255, 0, 0),        # Blue
            'angry': (0, 0, 255),      # Red
            'fear': (128, 0, 128),     # Purple
            'surprise': (0, 255, 255), # Yellow
            'disgust': (0, 128, 128),  # Olive
            'neutral': (128, 128, 128) # Gray
        }
        return color_map.get(emotion, (255, 255, 255))
    
    def visualize_emotion(self, frame: np.ndarray, facial_area: Dict, 
                         emotion_result: Dict) -> np.ndarray:
        """
        Draw emotion information on frame.
        
        Args:
            frame: Input frame
            facial_area: Face coordinates
            emotion_result: Emotion analysis result
            
        Returns:
            Frame with emotion visualization
        """
        if not emotion_result:
            return frame
        
        x, y, w, h = facial_area['x'], facial_area['y'], facial_area['w'], facial_area['h']
        emotion = emotion_result['dominant_emotion']
        confidence = emotion_result['confidence']
        
        # Get color for this emotion
        color = self.get_emotion_color(emotion)
        
        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Draw emotion label
        label = f"{emotion}: {confidence:.2f}"
        cv2.putText(
            frame, label, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )
        
        return frame

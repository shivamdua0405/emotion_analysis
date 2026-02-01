"""
Face detection module using DeepFace library.
Optimized for CPU-based processing.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from deepface import DeepFace
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceDetector:
    """Wrapper for face detection using DeepFace with multiple backend options."""
    
    def __init__(self, detector_backend='opencv', enforce_detection=True):
        """
        Initialize face detector.
        
        Args:
            detector_backend: Detection backend ('opencv', 'mtcnn', 'retinaface', 'ssd')
                             'opencv' is fastest for CPU, 'mtcnn' is more accurate
            enforce_detection: If True, raises exception when no face detected
        """
        self.detector_backend = detector_backend
        self.enforce_detection = enforce_detection
        logger.info(f"Initialized FaceDetector with backend: {detector_backend}")
    
    def detect_faces(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect all faces in a frame.
        
        Args:
            frame: Input frame (BGR format from OpenCV)
            
        Returns:
            List of dictionaries containing face information:
            - 'facial_area': dict with x, y, w, h coordinates
            - 'confidence': detection confidence score
        """
        try:
            # DeepFace expects RGB format
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = DeepFace.extract_faces(
                img_path=rgb_frame,
                detector_backend=self.detector_backend,
                enforce_detection=self.enforce_detection,
                align=True
            )
            
            return faces
            
        except Exception as e:
            if self.enforce_detection:
                logger.warning(f"No faces detected: {e}")
                return []
            else:
                return []
    
    def get_largest_face(self, faces: List[Dict]) -> Optional[Dict]:
        """
        Get the largest face from detected faces (likely the main character).
        
        Args:
            faces: List of detected faces
            
        Returns:
            Dictionary containing largest face information, or None
        """
        if not faces:
            return None
        
        # Calculate area for each face and find the largest
        largest_face = max(
            faces,
            key=lambda f: f['facial_area']['w'] * f['facial_area']['h']
        )
        
        return largest_face
    
    def extract_face_region(self, frame: np.ndarray, facial_area: Dict) -> np.ndarray:
        """
        Extract face region from frame based on facial area coordinates.
        
        Args:
            frame: Input frame
            facial_area: Dictionary with x, y, w, h coordinates
            
        Returns:
            Cropped face region
        """
        x = facial_area['x']
        y = facial_area['y']
        w = facial_area['w']
        h = facial_area['h']
        
        # Ensure coordinates are within frame bounds
        h_frame, w_frame = frame.shape[:2]
        x = max(0, x)
        y = max(0, y)
        w = min(w, w_frame - x)
        h = min(h, h_frame - y)
        
        face_region = frame[y:y+h, x:x+w]
        return face_region
    
    def draw_face_box(self, frame: np.ndarray, facial_area: Dict, 
                      label: str = "", color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """
        Draw bounding box around detected face.
        
        Args:
            frame: Input frame
            facial_area: Dictionary with x, y, w, h coordinates
            label: Text label to display above box
            color: Box color in BGR format
            
        Returns:
            Frame with drawn bounding box
        """
        x = facial_area['x']
        y = facial_area['y']
        w = facial_area['w']
        h = facial_area['h']
        
        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Draw label if provided
        if label:
            cv2.putText(
                frame, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
        
        return frame

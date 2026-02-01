"""src.tracking.face_tracker

Face tracking module using face embeddings for character identification across frames.

This implementation uses DeepFace embeddings to avoid the Windows dlib/CMake
installation pain that comes with face_recognition.
"""

from __future__ import annotations

from deepface import DeepFace
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
import cv2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceTracker:
    """Tracks specific character across video frames using face embeddings."""
    
    def __init__(
        self,
        distance_threshold: float = 0.35,
        model: str = 'Facenet',
        distance_metric: str = 'cosine',
        normalize_embeddings: bool = True,
    ):
        """
        Initialize face tracker using DeepFace embeddings.
        
        Args:
            distance_threshold: Maximum distance to consider faces as matching.
                               For cosine distance, typical values are ~0.25-0.45.
            model: Embedding model name (Facenet, Facenet512, VGGFace, OpenFace, etc.)
            distance_metric: 'cosine' or 'euclidean'
            normalize_embeddings: Whether to L2-normalize embeddings before distance
        """
        self.distance_threshold = distance_threshold
        self.model = model
        self.distance_metric = distance_metric
        self.normalize_embeddings = normalize_embeddings
        self.reference_encoding = None
        self.reference_encodings = []  # Multiple reference embeddings for robustness
        logger.info(
            f"FaceTracker initialized - model: {model}, metric: {distance_metric}, "
            f"threshold: {distance_threshold}"
        )

    def _maybe_normalize(self, embedding: np.ndarray) -> np.ndarray:
        if not self.normalize_embeddings:
            return embedding

        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-12:
            return embedding
        return embedding / norm
    
    def generate_encoding(self, frame: np.ndarray, facial_area: Optional[Dict] = None) -> Optional[np.ndarray]:
        """
        Generate face embedding from frame using DeepFace.
        
        Args:
            frame: Input frame (BGR format from OpenCV)
            facial_area: Optional dict with x, y, w, h to specify face location
            
        Returns:
            Face embedding vector (numpy array) or None
        """
        try:
            if facial_area:
                x, y, w, h = facial_area['x'], facial_area['y'], facial_area['w'], facial_area['h']
                face_region = frame[y : y + h, x : x + w]
            else:
                face_region = frame

            if face_region is None or face_region.size == 0:
                return None

            # DeepFace works best with RGB arrays.
            rgb = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)

            # DeepFace versions differ slightly in accepted kwargs (e.g., "silent").
            # We crop the face, so we can skip detection for speed.
            try:
                embedding_obj = DeepFace.represent(
                    img_path=rgb,
                    model_name=self.model,
                    detector_backend="skip",
                    enforce_detection=False,
                )
            except TypeError:
                # Fallback for older/newer DeepFace signatures.
                embedding_obj = DeepFace.represent(
                    img_path=rgb,
                    model_name=self.model,
                    enforce_detection=False,
                )

            if isinstance(embedding_obj, dict):
                embedding_obj = [embedding_obj]

            if embedding_obj and len(embedding_obj) > 0 and 'embedding' in embedding_obj[0]:
                return np.array(embedding_obj[0]['embedding'], dtype=np.float32)
            return None

        except Exception as e:
            logger.warning(f"Encoding generation failed: {e}")
            return None
    
    def set_reference_encoding(self, frame: np.ndarray, facial_area: Dict) -> bool:
        """
        Set reference encoding for the main character.
        
        Args:
            frame: Frame containing the main character
            facial_area: Facial area of the main character
            
        Returns:
            True if successful, False otherwise
        """
        encoding = self.generate_encoding(frame, facial_area)
        
        if encoding is not None:
            self.reference_encoding = self._maybe_normalize(encoding)
            self.reference_encodings = [self.reference_encoding]  # Initialize multi-ref list
            logger.info("Reference encoding set successfully")
            return True
        else:
            logger.error("Failed to set reference encoding")
            return False
    
    def add_reference_encoding(self, frame: np.ndarray, facial_area: Dict) -> bool:
        """
        Add another reference encoding for better multi-angle tracking.
        
        Args:
            frame: Frame containing the character
            facial_area: Facial area of the character
            
        Returns:
            True if successful
        """
        encoding = self.generate_encoding(frame, facial_area)
        if encoding is not None:
            self.reference_encodings.append(self._maybe_normalize(encoding))
            return True
        return False
    
    def match_face(self, frame: np.ndarray, facial_area: Dict) -> Tuple[bool, float]:
        """
        Check if face matches any of the reference encodings.
        Uses best match among all references.
        
        Args:
            frame: Current frame
            facial_area: Detected face location
            
        Returns:
            (is_match: bool, confidence: float)
        """
        if self.reference_encoding is None and not self.reference_encodings:
            logger.warning("No reference encoding set")
            return False, 0.0
        
        encoding = self.generate_encoding(frame, facial_area)
        if encoding is None:
            return False, 0.0

        encoding = self._maybe_normalize(encoding)
        
        # Check against all reference encodings and use best match
        best_confidence = -1.0
        best_distance = float('inf')
        
        refs_to_check = self.reference_encodings if self.reference_encodings else [self.reference_encoding]
        
        for ref_enc in refs_to_check:
            if self.distance_metric == 'cosine':
                cosine_similarity = float(np.dot(ref_enc, encoding))
                distance = float(1.0 - cosine_similarity)
            else:
                distance = float(np.linalg.norm(ref_enc - encoding))
            
            confidence = float(max(0.0, (1.0 - distance)))
            if confidence > best_confidence:
                best_confidence = confidence
                best_distance = distance

        is_match = best_distance <= self.distance_threshold

        return is_match, best_confidence
    
    def track_in_frame(self, frame: np.ndarray, detected_faces: List[Dict]) -> Optional[Dict]:
        """
        Find reference character among detected faces in frame.
        Uses a best-match approach: if any face is reasonably similar, pick the best one.
        
        Args:
            frame: Current frame
            detected_faces: List of detected face locations
            
        Returns:
            Best matching face dict or None
        """
        if not detected_faces or self.reference_encoding is None:
            return None

        best_face: Optional[Dict] = None
        best_confidence = -1.0
        
        # We'll track the best match even if below threshold, 
        # but only return it if it's at least somewhat similar
        min_acceptable_confidence = 0.2  # Very lenient - picks best match if remotely similar

        for face in detected_faces:
            facial_area = face.get('facial_area') if isinstance(face, dict) else None
            if not facial_area:
                continue

            is_match, confidence = self.match_face(frame, facial_area)
            
            # Accept if it passes threshold OR if it's the best match we've seen
            # and meets minimum acceptability
            if confidence > best_confidence and confidence >= min_acceptable_confidence:
                best_confidence = confidence
                best_face = dict(face)
                best_face['tracking_confidence'] = confidence

        return best_face
    
    def batch_track(self, frames: List[np.ndarray], faces_per_frame: List[List[Dict]]) -> List[Optional[Dict]]:
        """
        Track character across multiple frames (batch processing).
        
        Args:
            frames: List of frames
            faces_per_frame: List of detected faces for each frame
            
        Returns:
            List of matched faces (or None) for each frame
        """
        results = []
        
        for frame, faces in zip(frames, faces_per_frame):
            matched_face = self.track_in_frame(frame, faces)
            results.append(matched_face)
        
        return results

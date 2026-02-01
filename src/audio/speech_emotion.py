"""
Speech Emotion Recognition Module.
Detects emotions from human speech/voice in audio.
"""

import logging
import numpy as np
from typing import Optional, List, Dict
from pathlib import Path

logger = logging.getLogger(__name__)


class SpeechEmotionAnalyzer:
    """Analyzes emotions from speech using pre-trained models."""
    
    # Emotion mapping to standardize with face emotions
    EMOTION_MAP = {
        'angry': 'angry',
        'anger': 'angry',
        'disgust': 'disgust',
        'fear': 'fear',
        'fearful': 'fear',
        'happy': 'happy',
        'happiness': 'happy',
        'joy': 'happy',
        'sad': 'sad',
        'sadness': 'sad',
        'surprise': 'surprise',
        'surprised': 'surprise',
        'neutral': 'neutral',
        'calm': 'neutral',
        'ps': 'surprise',  # pleasant surprise
        'other': 'neutral'
    }
    
    def __init__(self, model_name: str = "superb/hubert-large-superb-er"):
        """
        Initialize Speech Emotion Analyzer.
        
        Args:
            model_name: HuggingFace model for speech emotion recognition
        """
        self.model_name = model_name
        self.model = None
        self.feature_extractor = None
        self._load_model()
        
    def _load_model(self):
        """Load the speech emotion recognition model."""
        try:
            from transformers import pipeline, AutoFeatureExtractor, AutoModelForAudioClassification
            import torch
            
            logger.info(f"Loading speech emotion model: {self.model_name}")
            
            # Use pipeline for easier inference
            self.classifier = pipeline(
                "audio-classification",
                model=self.model_name,
                device=-1  # CPU
            )
            
            logger.info("Speech emotion model loaded successfully")
            
        except Exception as e:
            logger.warning(f"Failed to load HuggingFace model: {e}")
            logger.info("Falling back to librosa feature-based analysis")
            self.classifier = None
    
    def analyze_audio(self, audio_path: str, segment_duration: float = 3.0) -> List[Dict]:
        """
        Analyze emotions in audio file, segmented by time.
        
        Args:
            audio_path: Path to audio file
            segment_duration: Duration of each analysis segment in seconds
            
        Returns:
            List of emotion detections with timestamps
        """
        try:
            import librosa
            import soundfile as sf
        except ImportError as e:
            logger.error(f"Required library not installed: {e}")
            return []
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=16000)
        total_duration = librosa.get_duration(y=y, sr=sr)
        
        logger.info(f"Analyzing speech emotions in {total_duration:.1f}s audio")
        
        results = []
        segment_samples = int(segment_duration * sr)
        
        for i, start_sample in enumerate(range(0, len(y), segment_samples)):
            end_sample = min(start_sample + segment_samples, len(y))
            segment = y[start_sample:end_sample]
            
            if len(segment) < sr * 0.5:  # Skip segments < 0.5s
                continue
            
            timestamp = start_sample / sr
            
            # Check if segment has speech (voice activity detection)
            if not self._has_speech(segment, sr):
                continue
            
            # Analyze emotion
            emotion_result = self._analyze_segment(segment, sr)
            
            if emotion_result:
                emotion_result['timestamp'] = timestamp
                emotion_result['source'] = 'speech'
                results.append(emotion_result)
        
        logger.info(f"Detected speech emotions in {len(results)} segments")
        return results
    
    def _has_speech(self, audio_segment: np.ndarray, sr: int) -> bool:
        """
        Simple voice activity detection.
        
        Returns True if the segment likely contains speech.
        """
        import librosa
        
        # Check energy level
        rms = librosa.feature.rms(y=audio_segment)[0]
        avg_energy = np.mean(rms)
        
        # Check zero crossing rate (speech has moderate ZCR)
        zcr = librosa.feature.zero_crossing_rate(audio_segment)[0]
        avg_zcr = np.mean(zcr)
        
        # Thresholds for speech detection
        has_sufficient_energy = avg_energy > 0.01
        has_speech_like_zcr = 0.02 < avg_zcr < 0.3
        
        return has_sufficient_energy and has_speech_like_zcr
    
    def _analyze_segment(self, segment: np.ndarray, sr: int) -> Optional[Dict]:
        """Analyze a single audio segment for emotion."""
        
        if self.classifier is not None:
            return self._analyze_with_model(segment, sr)
        else:
            return self._analyze_with_features(segment, sr)
    
    def _analyze_with_model(self, segment: np.ndarray, sr: int) -> Optional[Dict]:
        """Analyze using HuggingFace model."""
        try:
            # Classifier expects dict with array and sampling_rate
            result = self.classifier({
                "array": segment,
                "sampling_rate": sr
            })
            
            if result:
                # Get top prediction
                top = result[0]
                emotion_raw = top['label'].lower()
                emotion = self.EMOTION_MAP.get(emotion_raw, 'neutral')
                confidence = top['score']
                
                return {
                    'emotion': emotion,
                    'confidence': float(confidence),
                    'raw_label': emotion_raw,
                    'all_scores': {r['label']: r['score'] for r in result[:5]}
                }
        except Exception as e:
            logger.warning(f"Model inference failed: {e}")
            return self._analyze_with_features(segment, sr)
        
        return None
    
    def _analyze_with_features(self, segment: np.ndarray, sr: int) -> Optional[Dict]:
        """
        Fallback: Analyze using librosa audio features.
        Uses acoustic features to estimate emotion.
        """
        import librosa
        
        try:
            # Extract features
            # Pitch (fundamental frequency)
            pitches, magnitudes = librosa.piptrack(y=segment, sr=sr)
            pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
            
            # Energy
            rms = librosa.feature.rms(y=segment)[0]
            energy_mean = np.mean(rms)
            energy_std = np.std(rms)
            
            # Spectral features
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=segment, sr=sr))
            spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=segment, sr=sr))
            
            # Tempo/rhythm
            tempo, _ = librosa.beat.beat_track(y=segment, sr=sr)
            tempo = float(tempo) if not isinstance(tempo, np.ndarray) else float(tempo[0]) if len(tempo) > 0 else 120.0
            
            # Simple rule-based emotion estimation
            emotion, confidence = self._features_to_emotion(
                pitch_mean, energy_mean, energy_std,
                spectral_centroid, spectral_rolloff, tempo
            )
            
            return {
                'emotion': emotion,
                'confidence': confidence,
                'method': 'feature_based',
                'features': {
                    'pitch': float(pitch_mean),
                    'energy': float(energy_mean),
                    'tempo': float(tempo)
                }
            }
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            return None
    
    def _features_to_emotion(self, pitch: float, energy: float, energy_var: float,
                            spectral_centroid: float, spectral_rolloff: float,
                            tempo: float) -> tuple:
        """
        Map acoustic features to emotion using simple rules.
        Based on acoustic correlates of emotion research.
        """
        # Normalize features (rough estimates)
        pitch_norm = min(pitch / 400, 1.0)  # Normalize to 0-1
        energy_norm = min(energy / 0.1, 1.0)
        tempo_norm = min(tempo / 180, 1.0)
        
        # High arousal emotions (angry, fear, happy)
        arousal = (energy_norm + tempo_norm + energy_var * 10) / 3
        
        # Valence estimation (positive vs negative)
        # Higher pitch + moderate energy tends to be positive
        valence = (pitch_norm * 0.5 + (1 - energy_var * 5)) / 2
        
        # Map to emotion based on arousal-valence
        if arousal > 0.7:
            if valence > 0.5:
                return 'happy', 0.5 + arousal * 0.3
            else:
                return 'angry', 0.5 + arousal * 0.3
        elif arousal < 0.3:
            if valence > 0.5:
                return 'neutral', 0.6
            else:
                return 'sad', 0.5 + (1 - arousal) * 0.2
        else:
            if valence > 0.6:
                return 'happy', 0.5
            elif valence < 0.4:
                return 'fear', 0.4
            else:
                return 'neutral', 0.6

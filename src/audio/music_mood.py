"""
Music Mood Analysis Module.
Detects mood/emotion from background music using audio features.
"""

import logging
import numpy as np
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)


class MusicMoodAnalyzer:
    """
    Analyzes mood from music using acoustic features.
    
    Uses the arousal-valence model mapped to discrete emotions.
    """
    
    # Mood to emotion mapping
    MOOD_TO_EMOTION = {
        'happy': 'happy',
        'energetic': 'happy',
        'excited': 'surprise',
        'tense': 'fear',
        'angry': 'angry',
        'sad': 'sad',
        'melancholic': 'sad',
        'calm': 'neutral',
        'relaxed': 'neutral',
        'peaceful': 'neutral'
    }
    
    def __init__(self, segment_duration: float = 5.0):
        """
        Initialize Music Mood Analyzer.
        
        Args:
            segment_duration: Duration of each analysis segment in seconds
        """
        self.segment_duration = segment_duration
        logger.info(f"MusicMoodAnalyzer initialized - segment_duration: {segment_duration}s")
    
    def analyze_audio(self, audio_path: str) -> List[Dict]:
        """
        Analyze mood in audio file, segmented by time.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            List of mood detections with timestamps
        """
        try:
            import librosa
        except ImportError as e:
            logger.error(f"librosa not installed: {e}")
            return []
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=22050)  # Standard for music
        total_duration = librosa.get_duration(y=y, sr=sr)
        
        logger.info(f"Analyzing music mood in {total_duration:.1f}s audio")
        
        results = []
        segment_samples = int(self.segment_duration * sr)
        
        for i, start_sample in enumerate(range(0, len(y), segment_samples)):
            end_sample = min(start_sample + segment_samples, len(y))
            segment = y[start_sample:end_sample]
            
            if len(segment) < sr * 1.0:  # Skip segments < 1s
                continue
            
            timestamp = start_sample / sr
            
            # Analyze mood
            mood_result = self._analyze_segment(segment, sr)
            
            if mood_result:
                mood_result['timestamp'] = timestamp
                mood_result['source'] = 'music'
                results.append(mood_result)
        
        logger.info(f"Analyzed music mood in {len(results)} segments")
        return results
    
    def _analyze_segment(self, segment: np.ndarray, sr: int) -> Optional[Dict]:
        """Analyze mood of a single audio segment."""
        import librosa
        
        try:
            # Extract features
            features = self._extract_features(segment, sr)
            
            # Calculate arousal and valence
            arousal = self._calculate_arousal(features)
            valence = self._calculate_valence(features)
            
            # Map to mood/emotion
            mood, emotion, confidence = self._arousal_valence_to_emotion(arousal, valence)
            
            return {
                'mood': mood,
                'emotion': emotion,
                'confidence': confidence,
                'arousal': arousal,
                'valence': valence,
                'features': features
            }
            
        except Exception as e:
            logger.error(f"Music mood analysis failed: {e}")
            return None
    
    def _extract_features(self, segment: np.ndarray, sr: int) -> Dict:
        """Extract acoustic features for mood analysis."""
        import librosa
        
        features = {}
        
        # Tempo (BPM)
        tempo, beat_frames = librosa.beat.beat_track(y=segment, sr=sr)
        features['tempo'] = float(tempo) if not isinstance(tempo, np.ndarray) else float(tempo[0]) if len(tempo) > 0 else 120.0
        
        # Energy (RMS)
        rms = librosa.feature.rms(y=segment)[0]
        features['energy_mean'] = float(np.mean(rms))
        features['energy_std'] = float(np.std(rms))
        
        # Spectral features
        spectral_centroid = librosa.feature.spectral_centroid(y=segment, sr=sr)[0]
        features['spectral_centroid'] = float(np.mean(spectral_centroid))
        
        spectral_rolloff = librosa.feature.spectral_rolloff(y=segment, sr=sr)[0]
        features['spectral_rolloff'] = float(np.mean(spectral_rolloff))
        
        spectral_contrast = librosa.feature.spectral_contrast(y=segment, sr=sr)
        features['spectral_contrast'] = float(np.mean(spectral_contrast))
        
        # Chroma features (musical content)
        chroma = librosa.feature.chroma_stft(y=segment, sr=sr)
        features['chroma_mean'] = float(np.mean(chroma))
        features['chroma_std'] = float(np.std(chroma))
        
        # Mode estimation (major/minor)
        # Major keys tend to sound "happier", minor keys "sadder"
        chroma_cq = librosa.feature.chroma_cqt(y=segment, sr=sr)
        features['mode_major'] = float(self._estimate_mode(chroma_cq))
        
        # Zero crossing rate (noisiness/percussiveness)
        zcr = librosa.feature.zero_crossing_rate(segment)[0]
        features['zcr'] = float(np.mean(zcr))
        
        # MFCCs (timbral texture)
        mfccs = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=13)
        features['mfcc_mean'] = float(np.mean(mfccs[1:]))  # Skip first (energy)
        
        return features
    
    def _estimate_mode(self, chroma: np.ndarray) -> float:
        """
        Estimate if music is in major or minor mode.
        
        Returns value between 0 (minor) and 1 (major).
        """
        # Simplified mode estimation using chroma profile
        # Major scale: strong 1, 3, 5 (C, E, G in C major)
        # Minor scale: strong 1, b3, 5 (C, Eb, G in C minor)
        
        chroma_mean = np.mean(chroma, axis=1)
        
        # Find likely root note
        root = np.argmax(chroma_mean)
        
        # Check major third vs minor third
        major_third = (root + 4) % 12
        minor_third = (root + 3) % 12
        
        major_strength = chroma_mean[major_third]
        minor_strength = chroma_mean[minor_third]
        
        if major_strength + minor_strength > 0:
            return major_strength / (major_strength + minor_strength)
        return 0.5
    
    def _calculate_arousal(self, features: Dict) -> float:
        """
        Calculate arousal (energy level) from features.
        
        High arousal: fast, loud, high frequency
        Low arousal: slow, quiet, low frequency
        """
        # Normalize features
        tempo_norm = min(features['tempo'] / 180, 1.0)  # 180 BPM = max
        energy_norm = min(features['energy_mean'] / 0.15, 1.0)
        spectral_norm = min(features['spectral_centroid'] / 5000, 1.0)
        zcr_norm = min(features['zcr'] / 0.2, 1.0)
        
        # Weighted combination
        arousal = (
            tempo_norm * 0.35 +
            energy_norm * 0.30 +
            spectral_norm * 0.20 +
            zcr_norm * 0.15
        )
        
        return float(np.clip(arousal, 0, 1))
    
    def _calculate_valence(self, features: Dict) -> float:
        """
        Calculate valence (positive/negative) from features.
        
        High valence: major mode, bright timbre
        Low valence: minor mode, dark timbre
        """
        # Mode is strongest indicator
        mode_contrib = features['mode_major']
        
        # Spectral brightness
        brightness = min(features['spectral_centroid'] / 4000, 1.0)
        
        # Chroma consistency (more consistent = more consonant = happier)
        chroma_consistency = 1 - min(features['chroma_std'] / 0.3, 1.0)
        
        # Weighted combination
        valence = (
            mode_contrib * 0.50 +
            brightness * 0.25 +
            chroma_consistency * 0.25
        )
        
        return float(np.clip(valence, 0, 1))
    
    def _arousal_valence_to_emotion(self, arousal: float, valence: float) -> tuple:
        """
        Map arousal-valence to discrete mood and emotion.
        
        Arousal: Low (calm) to High (excited)
        Valence: Low (negative) to High (positive)
        """
        # Quadrant-based mapping
        if arousal > 0.6:  # High arousal
            if valence > 0.55:
                mood = 'energetic'
                emotion = 'happy'
                confidence = 0.5 + (arousal + valence) / 4
            elif valence < 0.45:
                mood = 'tense'
                emotion = 'angry' if arousal > 0.7 else 'fear'
                confidence = 0.5 + (arousal + (1 - valence)) / 4
            else:
                mood = 'excited'
                emotion = 'surprise'
                confidence = 0.5
        elif arousal < 0.4:  # Low arousal
            if valence > 0.55:
                mood = 'relaxed'
                emotion = 'neutral'
                confidence = 0.6
            elif valence < 0.45:
                mood = 'sad'
                emotion = 'sad'
                confidence = 0.5 + ((1 - arousal) + (1 - valence)) / 4
            else:
                mood = 'calm'
                emotion = 'neutral'
                confidence = 0.55
        else:  # Medium arousal
            if valence > 0.55:
                mood = 'happy'
                emotion = 'happy'
                confidence = 0.5 + valence / 3
            elif valence < 0.45:
                mood = 'melancholic'
                emotion = 'sad'
                confidence = 0.5 + (1 - valence) / 3
            else:
                mood = 'calm'
                emotion = 'neutral'
                confidence = 0.5
        
        return mood, emotion, float(np.clip(confidence, 0, 1))
    
    def get_overall_mood(self, results: List[Dict]) -> Dict:
        """
        Get overall mood summary from segment results.
        
        Args:
            results: List of segment analysis results
            
        Returns:
            Dictionary with overall mood statistics
        """
        if not results:
            return {'dominant_mood': 'unknown', 'dominant_emotion': 'neutral'}
        
        # Count moods
        mood_counts = {}
        emotion_counts = {}
        arousal_values = []
        valence_values = []
        
        for r in results:
            mood = r.get('mood', 'unknown')
            emotion = r.get('emotion', 'neutral')
            mood_counts[mood] = mood_counts.get(mood, 0) + 1
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            arousal_values.append(r.get('arousal', 0.5))
            valence_values.append(r.get('valence', 0.5))
        
        dominant_mood = max(mood_counts, key=mood_counts.get)
        dominant_emotion = max(emotion_counts, key=emotion_counts.get)
        
        return {
            'dominant_mood': dominant_mood,
            'dominant_emotion': dominant_emotion,
            'mood_distribution': mood_counts,
            'emotion_distribution': emotion_counts,
            'average_arousal': float(np.mean(arousal_values)),
            'average_valence': float(np.mean(valence_values)),
            'total_segments': len(results)
        }

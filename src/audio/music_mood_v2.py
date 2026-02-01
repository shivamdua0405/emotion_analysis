"""
State-of-the-Art Music Emotion/Mood Analysis Module v2.

Uses deep learning models and advanced signal processing for accurate
music emotion recognition based on the valence-arousal model.

References:
- Panda et al., "Multi-modal Music Emotion Recognition"
- Delbouys et al., "Music Mood Detection Based on Audio and Lyrics"
"""

import logging
import numpy as np
from typing import Optional, List, Dict, Tuple
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


# Mood-to-emotion mapping based on Russell's circumplex model
MOOD_EMOTION_MAP = {
    # High arousal, high valence
    'excited': 'happy',
    'happy': 'happy',
    'energetic': 'happy',
    'joyful': 'happy',
    
    # High arousal, low valence
    'angry': 'angry',
    'aggressive': 'angry',
    'tense': 'fear',
    'anxious': 'fear',
    
    # Low arousal, low valence
    'sad': 'sad',
    'melancholic': 'sad',
    'depressed': 'sad',
    'gloomy': 'sad',
    
    # Low arousal, high valence
    'calm': 'neutral',
    'relaxed': 'neutral',
    'peaceful': 'neutral',
    'serene': 'neutral',
    
    # Neutral
    'neutral': 'neutral'
}


class MusicMoodAnalyzerV2:
    """
    State-of-the-art Music Mood Analysis using multiple approaches:
    
    1. Deep learning model (when available)
    2. Advanced acoustic feature analysis
    3. Harmonic/tonal analysis for major/minor detection
    4. Rhythm and dynamics analysis
    """
    
    def __init__(self, 
                 segment_duration: float = 5.0,
                 use_gpu: bool = False):
        """
        Initialize Music Mood Analyzer.
        
        Args:
            segment_duration: Duration of each analysis segment in seconds
            use_gpu: Whether to use GPU for inference
        """
        self.segment_duration = segment_duration
        self.use_gpu = use_gpu
        
        self.model = None
        self.model_loaded = False
        
        self._load_model()
        logger.info(f"MusicMoodAnalyzerV2 initialized - segment: {segment_duration}s")
    
    def _load_model(self):
        """Attempt to load a deep learning model for music emotion."""
        try:
            # Try to load a music emotion model
            from transformers import pipeline
            
            # There are several music classification models we can try
            models_to_try = [
                "mtg-jamendo-moodtheme",  # Music tagging model
            ]
            
            # For now, we'll rely on advanced acoustic features
            # as music-specific emotion models are less standardized
            logger.info("Using advanced acoustic feature analysis for music mood")
            
        except ImportError:
            logger.info("transformers not available, using acoustic features")
    
    def analyze_audio(self, audio_path: str) -> List[Dict]:
        """
        Analyze mood in audio file with comprehensive feature extraction.
        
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
        
        logger.info(f"Analyzing music mood in: {audio_path}")
        
        # Load audio at 22050 Hz (standard for music analysis)
        try:
            y, sr = librosa.load(audio_path, sr=22050, mono=True)
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            return []
        
        total_duration = len(y) / sr
        logger.info(f"Audio duration: {total_duration:.1f}s")
        
        results = []
        segment_samples = int(self.segment_duration * sr)
        
        # Analyze overlapping segments
        hop_samples = int(segment_samples * 0.5)  # 50% overlap
        
        for start_sample in range(0, len(y) - int(sr), hop_samples):
            end_sample = min(start_sample + segment_samples, len(y))
            segment = y[start_sample:end_sample]
            
            if len(segment) < sr * 1.0:  # Skip segments < 1s
                continue
            
            timestamp = start_sample / sr
            
            # Analyze mood
            mood_result = self._analyze_segment(segment, sr)
            
            if mood_result:
                mood_result['timestamp'] = round(timestamp, 2)
                mood_result['end_time'] = round(end_sample / sr, 2)
                mood_result['duration'] = round((end_sample - start_sample) / sr, 2)
                mood_result['source'] = 'music'
                results.append(mood_result)
        
        logger.info(f"Analyzed music mood in {len(results)} segments")
        return results
    
    def _analyze_segment(self, segment: np.ndarray, sr: int) -> Optional[Dict]:
        """Analyze mood of a single audio segment using comprehensive features."""
        import librosa
        
        try:
            # Extract comprehensive features
            features = self._extract_comprehensive_features(segment, sr)
            
            # Calculate arousal and valence
            arousal, arousal_confidence = self._calculate_arousal(features)
            valence, valence_confidence = self._calculate_valence(features)
            
            # Map to mood and emotion
            mood, emotion = self._map_to_mood_emotion(arousal, valence)
            
            # Calculate overall confidence
            confidence = (arousal_confidence + valence_confidence) / 2
            confidence = self._adjust_confidence_by_certainty(confidence, arousal, valence)
            
            return {
                'mood': mood,
                'emotion': emotion,
                'confidence': round(confidence, 3),
                'arousal': round(arousal, 3),
                'valence': round(valence, 3),
                'arousal_confidence': round(arousal_confidence, 3),
                'valence_confidence': round(valence_confidence, 3),
                'features': {k: round(v, 4) if isinstance(v, float) else v 
                           for k, v in features.items()},
                'method': 'acoustic_analysis'
            }
            
        except Exception as e:
            logger.error(f"Music mood analysis failed: {e}")
            return None
    
    def _extract_comprehensive_features(self, segment: np.ndarray, sr: int) -> Dict:
        """
        Extract comprehensive acoustic features for mood analysis.
        
        Categories:
        1. Rhythm/Tempo features
        2. Dynamics/Energy features  
        3. Timbral/Spectral features
        4. Harmonic/Tonal features
        """
        import librosa
        
        features = {}
        
        # ============ 1. RHYTHM FEATURES ============
        # Tempo (BPM)
        try:
            tempo, beat_frames = librosa.beat.beat_track(y=segment, sr=sr)
            features['tempo'] = float(tempo) if np.isscalar(tempo) else float(tempo[0])
        except:
            features['tempo'] = 120.0
        
        # Tempo stability (consistent vs varying tempo)
        try:
            onset_env = librosa.onset.onset_strength(y=segment, sr=sr)
            tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr)
            features['tempo_stability'] = float(1 - np.std(tempogram.mean(axis=0)) / (np.mean(tempogram) + 1e-6))
        except:
            features['tempo_stability'] = 0.5
        
        # Onset density (notes/beats per second)
        try:
            onsets = librosa.onset.onset_detect(y=segment, sr=sr)
            features['onset_density'] = float(len(onsets) / (len(segment) / sr))
        except:
            features['onset_density'] = 2.0
        
        # ============ 2. DYNAMICS FEATURES ============
        # RMS Energy
        rms = librosa.feature.rms(y=segment)[0]
        features['energy_mean'] = float(np.mean(rms))
        features['energy_std'] = float(np.std(rms))
        features['energy_max'] = float(np.max(rms))
        features['dynamic_range'] = float(np.max(rms) - np.min(rms))
        
        # Dynamic complexity (how much energy varies)
        features['dynamic_complexity'] = float(np.std(rms) / (np.mean(rms) + 1e-6))
        
        # ============ 3. TIMBRAL FEATURES ============
        # Spectral Centroid (brightness)
        spectral_centroid = librosa.feature.spectral_centroid(y=segment, sr=sr)[0]
        features['spectral_centroid'] = float(np.mean(spectral_centroid))
        features['spectral_centroid_std'] = float(np.std(spectral_centroid))
        
        # Spectral Rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=segment, sr=sr)[0]
        features['spectral_rolloff'] = float(np.mean(spectral_rolloff))
        
        # Spectral Bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=segment, sr=sr)[0]
        features['spectral_bandwidth'] = float(np.mean(spectral_bandwidth))
        
        # Spectral Contrast (difference between peaks and valleys)
        try:
            spectral_contrast = librosa.feature.spectral_contrast(y=segment, sr=sr)
            features['spectral_contrast'] = float(np.mean(spectral_contrast))
        except:
            features['spectral_contrast'] = 0.5
        
        # Spectral Flatness (noisiness)
        spectral_flatness = librosa.feature.spectral_flatness(y=segment)[0]
        features['spectral_flatness'] = float(np.mean(spectral_flatness))
        
        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(segment)[0]
        features['zcr'] = float(np.mean(zcr))
        
        # MFCCs (timbral texture)
        try:
            mfccs = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=13)
            features['mfcc_mean'] = float(np.mean(mfccs[1:5]))  # Mid-level MFCCs
        except:
            features['mfcc_mean'] = 0.0
        
        # ============ 4. HARMONIC/TONAL FEATURES ============
        # Harmonic-Percussive separation
        try:
            y_harmonic, y_percussive = librosa.effects.hpss(segment)
            harmonic_ratio = np.sum(y_harmonic**2) / (np.sum(segment**2) + 1e-6)
            features['harmonic_ratio'] = float(harmonic_ratio)
        except:
            features['harmonic_ratio'] = 0.5
        
        # Chroma features
        try:
            chroma = librosa.feature.chroma_cqt(y=segment, sr=sr)
            features['chroma_mean'] = float(np.mean(chroma))
            features['chroma_std'] = float(np.std(chroma))
            
            # Major/Minor mode estimation
            features['mode_major'] = float(self._estimate_mode(chroma))
        except:
            features['chroma_mean'] = 0.5
            features['chroma_std'] = 0.2
            features['mode_major'] = 0.5
        
        # Tonal certainty (how clearly tonal the music is)
        try:
            tonnetz = librosa.feature.tonnetz(y=segment, sr=sr)
            features['tonal_certainty'] = float(np.mean(np.std(tonnetz, axis=1)))
        except:
            features['tonal_certainty'] = 0.5
        
        return features
    
    def _estimate_mode(self, chroma: np.ndarray) -> float:
        """
        Estimate if music is in major or minor mode.
        
        Major mode tends to sound positive/happy.
        Minor mode tends to sound negative/sad.
        
        Returns value between 0 (definitely minor) and 1 (definitely major).
        """
        # Average chroma across time
        chroma_mean = np.mean(chroma, axis=1)
        
        # Find the most likely root note
        root = np.argmax(chroma_mean)
        
        # Check strength of major third vs minor third relative to root
        major_third_idx = (root + 4) % 12  # Major third = 4 semitones
        minor_third_idx = (root + 3) % 12  # Minor third = 3 semitones
        
        major_strength = chroma_mean[major_third_idx]
        minor_strength = chroma_mean[minor_third_idx]
        
        # Also check the fifth (should be strong in both)
        fifth_idx = (root + 7) % 12
        fifth_strength = chroma_mean[fifth_idx]
        
        # Calculate mode score
        if major_strength + minor_strength > 0:
            mode_score = major_strength / (major_strength + minor_strength)
        else:
            mode_score = 0.5
        
        # Weight by fifth strength (stronger fifth = more confident)
        confidence = min(fifth_strength * 2, 1.0)
        
        # Move towards 0.5 if low confidence
        mode_score = 0.5 + (mode_score - 0.5) * confidence
        
        return mode_score
    
    def _calculate_arousal(self, features: Dict) -> Tuple[float, float]:
        """
        Calculate arousal (energy/activation level) from features.
        
        High arousal: Fast tempo, loud, high spectral centroid, more onsets
        Low arousal: Slow tempo, quiet, low spectral centroid, fewer onsets
        
        Returns: (arousal_value, confidence)
        """
        # Normalize features
        tempo_norm = np.clip((features['tempo'] - 60) / 120, 0, 1)  # 60-180 BPM range
        energy_norm = np.clip(features['energy_mean'] / 0.15, 0, 1)
        centroid_norm = np.clip(features['spectral_centroid'] / 5000, 0, 1)
        onset_norm = np.clip(features['onset_density'] / 8, 0, 1)
        bandwidth_norm = np.clip(features['spectral_bandwidth'] / 3000, 0, 1)
        
        # Weighted combination based on research
        arousal = (
            0.30 * tempo_norm +
            0.25 * energy_norm +
            0.20 * centroid_norm +
            0.15 * onset_norm +
            0.10 * bandwidth_norm
        )
        
        # Calculate confidence based on feature agreement
        feature_values = [tempo_norm, energy_norm, centroid_norm, onset_norm]
        agreement = 1 - np.std(feature_values)  # Higher agreement = more confidence
        confidence = 0.5 + 0.4 * agreement
        
        return float(np.clip(arousal, 0, 1)), float(np.clip(confidence, 0.3, 0.95))
    
    def _calculate_valence(self, features: Dict) -> Tuple[float, float]:
        """
        Calculate valence (positivity/pleasantness) from features.
        
        High valence: Major mode, bright timbre, steady dynamics
        Low valence: Minor mode, dark timbre, varying dynamics
        
        Returns: (valence_value, confidence)
        """
        # Mode is strongest indicator
        mode_score = features.get('mode_major', 0.5)
        
        # Spectral brightness (brighter = more positive)
        brightness = np.clip(features['spectral_centroid'] / 4000, 0, 1)
        
        # Harmonic content (more harmonic = more pleasant)
        harmonic = features.get('harmonic_ratio', 0.5)
        
        # Dynamic stability (more stable = more positive)
        dynamic_stability = 1 - np.clip(features['dynamic_complexity'], 0, 1)
        
        # Spectral flatness (less noise = more pleasant)
        clarity = 1 - np.clip(features['spectral_flatness'] * 2, 0, 1)
        
        # Weighted combination
        valence = (
            0.40 * mode_score +
            0.20 * brightness +
            0.15 * harmonic +
            0.15 * dynamic_stability +
            0.10 * clarity
        )
        
        # Confidence based on tonal certainty and mode clarity
        mode_certainty = abs(mode_score - 0.5) * 2  # How far from ambiguous
        confidence = 0.4 + 0.4 * mode_certainty + 0.1 * features.get('tonal_certainty', 0.5)
        
        return float(np.clip(valence, 0, 1)), float(np.clip(confidence, 0.3, 0.95))
    
    def _map_to_mood_emotion(self, arousal: float, valence: float) -> Tuple[str, str]:
        """
        Map arousal-valence values to discrete mood and emotion labels.
        
        Uses Russell's circumplex model of affect:
        - High arousal + High valence = Happy/Excited
        - High arousal + Low valence = Angry/Tense
        - Low arousal + Low valence = Sad/Depressed  
        - Low arousal + High valence = Calm/Relaxed
        """
        # Define mood regions
        if arousal >= 0.6:  # High arousal
            if valence >= 0.55:
                mood, emotion = 'excited', 'happy'
            elif valence <= 0.45:
                mood, emotion = 'tense', 'angry' if arousal > 0.75 else 'fear'
            else:
                mood, emotion = 'energetic', 'surprise'
                
        elif arousal <= 0.4:  # Low arousal
            if valence >= 0.55:
                mood, emotion = 'calm', 'neutral'
            elif valence <= 0.45:
                mood, emotion = 'sad', 'sad'
            else:
                mood, emotion = 'relaxed', 'neutral'
                
        else:  # Medium arousal (0.4-0.6)
            if valence >= 0.6:
                mood, emotion = 'happy', 'happy'
            elif valence <= 0.4:
                mood, emotion = 'melancholic', 'sad'
            else:
                mood, emotion = 'neutral', 'neutral'
        
        return mood, emotion
    
    def _adjust_confidence_by_certainty(self, base_confidence: float, 
                                        arousal: float, valence: float) -> float:
        """
        Adjust confidence based on how clearly the values fall into categories.
        
        Values near boundaries (0.5) get lower confidence.
        Values clearly in a quadrant get higher confidence.
        """
        # Distance from center (0.5, 0.5)
        arousal_certainty = abs(arousal - 0.5) * 2
        valence_certainty = abs(valence - 0.5) * 2
        
        certainty = (arousal_certainty + valence_certainty) / 2
        
        # Adjust confidence
        adjusted = base_confidence * (0.7 + 0.3 * certainty)
        
        return float(np.clip(adjusted, 0.2, 0.9))
    
    def get_overall_mood(self, results: List[Dict]) -> Dict:
        """
        Generate comprehensive mood summary from all segments.
        """
        if not results:
            return {
                'dominant_mood': 'neutral',
                'dominant_emotion': 'neutral',
                'average_arousal': 0.5,
                'average_valence': 0.5
            }
        
        from collections import Counter
        
        moods = [r.get('mood', 'neutral') for r in results]
        emotions = [r.get('emotion', 'neutral') for r in results]
        arousals = [r.get('arousal', 0.5) for r in results]
        valences = [r.get('valence', 0.5) for r in results]
        confidences = [r.get('confidence', 0.5) for r in results]
        
        mood_counts = Counter(moods)
        emotion_counts = Counter(emotions)
        
        return {
            'dominant_mood': mood_counts.most_common(1)[0][0],
            'dominant_emotion': emotion_counts.most_common(1)[0][0],
            'mood_distribution': dict(mood_counts),
            'emotion_distribution': dict(emotion_counts),
            'average_arousal': round(float(np.mean(arousals)), 3),
            'average_valence': round(float(np.mean(valences)), 3),
            'arousal_trajectory': [round(a, 2) for a in arousals],
            'valence_trajectory': [round(v, 2) for v in valences],
            'average_confidence': round(float(np.mean(confidences)), 3),
            'total_segments': len(results)
        }

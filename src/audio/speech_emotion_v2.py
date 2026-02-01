"""
State-of-the-Art Speech Emotion Recognition Module v2.

Uses multiple models for robust emotion detection:
1. Wav2Vec2 fine-tuned for emotion (primary)
2. HuBERT-based emotion recognition (secondary)
3. Acoustic feature-based ensemble (fallback)

References:
- Wav2Vec 2.0: A Framework for Self-Supervised Learning of Speech Representations
- Emotion Recognition from Speech using Wav2Vec 2.0 Embeddings
"""

import logging
import numpy as np
from typing import Optional, List, Dict, Tuple
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


# Standardized emotion labels (7 classes matching facial emotion)
STANDARD_EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Mapping from various model outputs to standard emotions
EMOTION_LABEL_MAP = {
    # Common mappings
    'angry': 'angry', 'anger': 'angry', 'ang': 'angry',
    'disgust': 'disgust', 'dis': 'disgust',
    'fear': 'fear', 'fearful': 'fear', 'fea': 'fear',
    'happy': 'happy', 'happiness': 'happy', 'hap': 'happy', 'joy': 'happy',
    'sad': 'sad', 'sadness': 'sad',
    'surprise': 'surprise', 'surprised': 'surprise', 'sur': 'surprise',
    'neutral': 'neutral', 'neu': 'neutral', 'calm': 'neutral',
    # Additional mappings
    'excited': 'happy', 'ps': 'surprise', 'other': 'neutral',
    'contempt': 'disgust', 'boredom': 'neutral',
}


class SpeechEmotionRecognizerV2:
    """
    State-of-the-art Speech Emotion Recognition using transformer models.
    
    Features:
    - Multiple model support with automatic fallback
    - Robust Voice Activity Detection (VAD)
    - Segment-level and utterance-level analysis
    - Confidence calibration
    - GPU/CPU automatic selection
    """
    
    # Recommended models in order of preference
    MODELS = [
        "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",  # Best accuracy
        "superb/wav2vec2-base-superb-er",  # Good general model
        "facebook/wav2vec2-large-xlsr-53",  # Fallback
    ]
    
    def __init__(self, 
                 model_name: Optional[str] = None,
                 use_gpu: bool = False,
                 vad_threshold: float = 0.02,
                 min_speech_duration: float = 0.5):
        """
        Initialize Speech Emotion Recognizer.
        
        Args:
            model_name: HuggingFace model name (uses best available if None)
            use_gpu: Whether to use GPU if available
            vad_threshold: Energy threshold for voice activity detection
            min_speech_duration: Minimum speech duration in seconds
        """
        self.model_name = model_name
        self.use_gpu = use_gpu
        self.vad_threshold = vad_threshold
        self.min_speech_duration = min_speech_duration
        
        self.model = None
        self.processor = None
        self.classifier = None
        self.device = None
        self.model_loaded = False
        
        self._load_model()
    
    def _load_model(self):
        """Load the best available speech emotion model."""
        try:
            import torch
            from transformers import pipeline, AutoFeatureExtractor, AutoModelForAudioClassification
            
            self.device = 0 if (self.use_gpu and torch.cuda.is_available()) else -1
            device_name = "GPU" if self.device == 0 else "CPU"
            
            models_to_try = [self.model_name] if self.model_name else self.MODELS
            
            for model_id in models_to_try:
                try:
                    logger.info(f"Loading speech emotion model: {model_id} on {device_name}")
                    
                    self.classifier = pipeline(
                        "audio-classification",
                        model=model_id,
                        device=self.device,
                        top_k=7  # Get all emotion scores
                    )
                    
                    self.model_name = model_id
                    self.model_loaded = True
                    logger.info(f"✓ Successfully loaded: {model_id}")
                    return
                    
                except Exception as e:
                    logger.warning(f"Failed to load {model_id}: {e}")
                    continue
            
            logger.warning("No transformer model loaded, will use acoustic features fallback")
            
        except ImportError as e:
            logger.warning(f"transformers/torch not available: {e}")
            logger.info("Will use acoustic feature-based emotion recognition")
    
    def analyze_audio(self, 
                     audio_path: str, 
                     segment_duration: float = 3.0,
                     overlap: float = 0.5) -> List[Dict]:
        """
        Analyze emotions in audio file with overlapping segments.
        
        Args:
            audio_path: Path to audio file (WAV preferred)
            segment_duration: Duration of each segment in seconds
            overlap: Overlap ratio between segments (0.0-0.9)
            
        Returns:
            List of emotion detections with timestamps and confidence
        """
        try:
            import librosa
            import soundfile as sf
        except ImportError as e:
            logger.error(f"Required library not installed: {e}")
            return []
        
        logger.info(f"Analyzing speech emotions in: {audio_path}")
        
        # Load audio at 16kHz (standard for speech models)
        try:
            y, sr = librosa.load(audio_path, sr=16000, mono=True)
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            return []
        
        total_duration = len(y) / sr
        logger.info(f"Audio duration: {total_duration:.1f}s, sample rate: {sr}Hz")
        
        # Segment parameters
        segment_samples = int(segment_duration * sr)
        hop_samples = int(segment_samples * (1 - overlap))
        min_samples = int(self.min_speech_duration * sr)
        
        results = []
        
        # Process overlapping segments
        for start_sample in range(0, len(y) - min_samples, hop_samples):
            end_sample = min(start_sample + segment_samples, len(y))
            segment = y[start_sample:end_sample]
            
            if len(segment) < min_samples:
                continue
            
            timestamp = start_sample / sr
            
            # Voice Activity Detection
            speech_ratio, is_speech = self._detect_speech(segment, sr)
            
            if not is_speech:
                continue
            
            # Analyze emotion
            emotion_result = self._analyze_segment(segment, sr)
            
            if emotion_result:
                emotion_result['timestamp'] = round(timestamp, 2)
                emotion_result['end_time'] = round((end_sample / sr), 2)
                emotion_result['duration'] = round((end_sample - start_sample) / sr, 2)
                emotion_result['speech_ratio'] = round(speech_ratio, 2)
                emotion_result['source'] = 'speech'
                results.append(emotion_result)
        
        # Apply temporal smoothing to reduce noise
        results = self._smooth_predictions(results)
        
        logger.info(f"Detected speech emotions in {len(results)} segments")
        return results
    
    def _detect_speech(self, audio: np.ndarray, sr: int) -> Tuple[float, bool]:
        """
        Robust Voice Activity Detection using multiple features.
        
        Returns:
            Tuple of (speech_ratio, is_speech)
        """
        import librosa
        
        frame_length = int(0.025 * sr)  # 25ms frames
        hop_length = int(0.010 * sr)     # 10ms hop
        
        # 1. Energy-based VAD
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        energy_threshold = np.percentile(rms, 30) + self.vad_threshold
        energy_speech_frames = rms > energy_threshold
        
        # 2. Zero Crossing Rate (speech has moderate ZCR)
        zcr = librosa.feature.zero_crossing_rate(audio, frame_length=frame_length, hop_length=hop_length)[0]
        zcr_speech_frames = (zcr > 0.02) & (zcr < 0.25)
        
        # 3. Spectral Flatness (speech has lower flatness than noise)
        flatness = librosa.feature.spectral_flatness(y=audio, hop_length=hop_length)[0]
        flatness_speech_frames = flatness < 0.5
        
        # Combine all features (majority voting)
        speech_frames = (energy_speech_frames.astype(int) + 
                        zcr_speech_frames.astype(int) + 
                        flatness_speech_frames.astype(int)) >= 2
        
        speech_ratio = np.mean(speech_frames)
        is_speech = speech_ratio > 0.3  # At least 30% of segment should be speech
        
        return speech_ratio, is_speech
    
    def _analyze_segment(self, segment: np.ndarray, sr: int) -> Optional[Dict]:
        """Analyze a single audio segment for emotion."""
        
        if self.model_loaded and self.classifier is not None:
            result = self._analyze_with_transformer(segment, sr)
            if result:
                return result
        
        # Fallback to acoustic features
        return self._analyze_with_acoustic_features(segment, sr)
    
    def _analyze_with_transformer(self, segment: np.ndarray, sr: int) -> Optional[Dict]:
        """Analyze using transformer model."""
        try:
            # Prepare input for model
            inputs = {
                "array": segment.astype(np.float32),
                "sampling_rate": sr
            }
            
            # Run inference
            predictions = self.classifier(inputs)
            
            if not predictions:
                return None
            
            # Process predictions
            all_scores = {}
            best_emotion = 'neutral'
            best_score = 0.0
            
            for pred in predictions:
                label = pred['label'].lower()
                score = pred['score']
                
                # Map to standard emotion
                mapped_emotion = EMOTION_LABEL_MAP.get(label, 'neutral')
                
                # Aggregate scores for same emotion
                if mapped_emotion in all_scores:
                    all_scores[mapped_emotion] = max(all_scores[mapped_emotion], score)
                else:
                    all_scores[mapped_emotion] = score
                
                if score > best_score:
                    best_score = score
                    best_emotion = mapped_emotion
            
            # Ensure all standard emotions have a score
            for emotion in STANDARD_EMOTIONS:
                if emotion not in all_scores:
                    all_scores[emotion] = 0.0
            
            # Calibrate confidence (model confidence is often overconfident)
            calibrated_confidence = self._calibrate_confidence(best_score, all_scores)
            
            return {
                'emotion': best_emotion,
                'confidence': round(calibrated_confidence, 3),
                'raw_confidence': round(best_score, 3),
                'all_emotions': {k: round(v, 3) for k, v in all_scores.items()},
                'method': 'transformer',
                'model': self.model_name
            }
            
        except Exception as e:
            logger.warning(f"Transformer inference failed: {e}")
            return None
    
    def _calibrate_confidence(self, raw_confidence: float, all_scores: Dict) -> float:
        """
        Calibrate model confidence using temperature scaling and entropy.
        """
        # Calculate prediction entropy (higher entropy = less confident)
        scores = np.array(list(all_scores.values()))
        scores = scores[scores > 0]
        if len(scores) > 1:
            probs = scores / scores.sum()
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            max_entropy = np.log(len(scores))
            uncertainty = entropy / max_entropy if max_entropy > 0 else 0
        else:
            uncertainty = 0
        
        # Temperature scaling (reduce overconfidence)
        temperature = 1.5
        calibrated = raw_confidence ** (1 / temperature)
        
        # Penalize high uncertainty
        calibrated = calibrated * (1 - 0.3 * uncertainty)
        
        return float(np.clip(calibrated, 0.1, 0.95))
    
    def _analyze_with_acoustic_features(self, segment: np.ndarray, sr: int) -> Optional[Dict]:
        """
        Fallback: Emotion recognition using acoustic features.
        Based on research on acoustic correlates of emotion.
        """
        import librosa
        
        try:
            features = self._extract_acoustic_features(segment, sr)
            emotion, confidence, all_scores = self._classify_with_features(features)
            
            return {
                'emotion': emotion,
                'confidence': round(confidence, 3),
                'all_emotions': all_scores,
                'method': 'acoustic_features',
                'features': {k: round(v, 3) if isinstance(v, float) else v 
                            for k, v in features.items()}
            }
            
        except Exception as e:
            logger.error(f"Acoustic feature analysis failed: {e}")
            return None
    
    def _extract_acoustic_features(self, audio: np.ndarray, sr: int) -> Dict:
        """
        Extract comprehensive acoustic features for emotion recognition.
        
        Based on: Schuller et al., "Speech Emotion Recognition: Two Decades in a Nutshell"
        """
        import librosa
        
        features = {}
        
        # 1. Prosodic features (pitch/F0)
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio, fmin=50, fmax=500, sr=sr
            )
            f0_valid = f0[~np.isnan(f0)]
            if len(f0_valid) > 0:
                features['f0_mean'] = float(np.mean(f0_valid))
                features['f0_std'] = float(np.std(f0_valid))
                features['f0_range'] = float(np.ptp(f0_valid))
                features['voiced_ratio'] = float(np.mean(voiced_flag))
            else:
                features['f0_mean'] = 150.0
                features['f0_std'] = 30.0
                features['f0_range'] = 100.0
                features['voiced_ratio'] = 0.3
        except:
            features['f0_mean'] = 150.0
            features['f0_std'] = 30.0
            features['f0_range'] = 100.0
            features['voiced_ratio'] = 0.3
        
        # 2. Energy features
        rms = librosa.feature.rms(y=audio)[0]
        features['energy_mean'] = float(np.mean(rms))
        features['energy_std'] = float(np.std(rms))
        features['energy_max'] = float(np.max(rms))
        features['energy_range'] = float(np.ptp(rms))
        
        # 3. Spectral features
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        features['spectral_centroid_mean'] = float(np.mean(spectral_centroid))
        features['spectral_centroid_std'] = float(np.std(spectral_centroid))
        
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
        features['spectral_rolloff_mean'] = float(np.mean(spectral_rolloff))
        
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
        features['spectral_bandwidth_mean'] = float(np.mean(spectral_bandwidth))
        
        # 4. MFCCs (timbral features)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        for i in range(13):
            features[f'mfcc_{i}_mean'] = float(np.mean(mfccs[i]))
            features[f'mfcc_{i}_std'] = float(np.std(mfccs[i]))
        
        # 5. Tempo/rhythm
        try:
            tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
            features['tempo'] = float(tempo) if np.isscalar(tempo) else float(tempo[0])
        except:
            features['tempo'] = 120.0
        
        # 6. Speech rate proxy (using ZCR variance)
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        features['zcr_mean'] = float(np.mean(zcr))
        features['zcr_std'] = float(np.std(zcr))
        
        return features
    
    def _classify_with_features(self, features: Dict) -> Tuple[str, float, Dict]:
        """
        Classify emotion using acoustic features with research-based rules.
        
        Based on acoustic correlates of emotion:
        - Happy: High F0, high energy, fast rate, high spectral centroid
        - Sad: Low F0, low energy, slow rate, low spectral centroid
        - Angry: High F0, high energy, fast rate, harsh voice (high ZCR)
        - Fear: High F0 variance, high energy variance, high rate
        - Neutral: Moderate values across all features
        """
        # Normalize features to 0-1 range
        f0_norm = np.clip((features['f0_mean'] - 100) / 200, 0, 1)
        f0_var_norm = np.clip(features['f0_std'] / 60, 0, 1)
        energy_norm = np.clip(features['energy_mean'] / 0.15, 0, 1)
        energy_var_norm = np.clip(features['energy_std'] / 0.05, 0, 1)
        spectral_norm = np.clip(features['spectral_centroid_mean'] / 4000, 0, 1)
        zcr_norm = np.clip(features['zcr_mean'] / 0.15, 0, 1)
        
        # Calculate emotion scores using fuzzy rules
        scores = {}
        
        # Happy: high pitch, high energy, bright timbre
        scores['happy'] = (
            0.3 * f0_norm +
            0.3 * energy_norm +
            0.2 * spectral_norm +
            0.2 * (1 - energy_var_norm)
        )
        
        # Sad: low pitch, low energy, dark timbre
        scores['sad'] = (
            0.3 * (1 - f0_norm) +
            0.3 * (1 - energy_norm) +
            0.2 * (1 - spectral_norm) +
            0.2 * (1 - f0_var_norm)
        )
        
        # Angry: high pitch, high energy, harsh (high ZCR)
        scores['angry'] = (
            0.25 * f0_norm +
            0.30 * energy_norm +
            0.25 * zcr_norm +
            0.20 * energy_var_norm
        )
        
        # Fear: high pitch variance, high energy variance
        scores['fear'] = (
            0.35 * f0_var_norm +
            0.35 * energy_var_norm +
            0.15 * f0_norm +
            0.15 * (1 - energy_norm)
        )
        
        # Surprise: similar to fear but with higher pitch
        scores['surprise'] = (
            0.30 * f0_norm +
            0.25 * f0_var_norm +
            0.25 * energy_var_norm +
            0.20 * spectral_norm
        )
        
        # Neutral: moderate values (distance from extremes)
        neutral_score = 1 - np.mean([
            abs(f0_norm - 0.5),
            abs(energy_norm - 0.5),
            abs(spectral_norm - 0.5),
            abs(zcr_norm - 0.5)
        ])
        scores['neutral'] = max(0.4, neutral_score)
        
        # Disgust: similar to angry but lower arousal
        scores['disgust'] = (
            0.25 * (1 - f0_norm) +
            0.25 * energy_norm +
            0.25 * zcr_norm +
            0.25 * (1 - spectral_norm)
        )
        
        # Find best emotion
        best_emotion = max(scores, key=scores.get)
        raw_score = scores[best_emotion]
        
        # Convert to confidence (scale appropriately)
        confidence = 0.4 + 0.5 * raw_score
        
        # Normalize all scores
        total = sum(scores.values())
        all_scores = {k: round(v / total, 3) for k, v in scores.items()}
        
        return best_emotion, confidence, all_scores
    
    def _smooth_predictions(self, results: List[Dict], window: int = 3) -> List[Dict]:
        """
        Apply temporal smoothing using majority voting.
        """
        if len(results) < window:
            return results
        
        smoothed = []
        half_window = window // 2
        
        for i, result in enumerate(results):
            start_idx = max(0, i - half_window)
            end_idx = min(len(results), i + half_window + 1)
            
            # Get emotions in window
            window_emotions = [results[j]['emotion'] for j in range(start_idx, end_idx)]
            
            # Majority vote
            from collections import Counter
            emotion_counts = Counter(window_emotions)
            smoothed_emotion = emotion_counts.most_common(1)[0][0]
            
            # Create smoothed result
            smoothed_result = result.copy()
            if smoothed_emotion != result['emotion']:
                smoothed_result['emotion'] = smoothed_emotion
                smoothed_result['original_emotion'] = result['emotion']
                smoothed_result['smoothed'] = True
            else:
                smoothed_result['smoothed'] = False
            
            smoothed.append(smoothed_result)
        
        return smoothed
    
    def get_emotion_summary(self, results: List[Dict]) -> Dict:
        """
        Generate comprehensive summary of emotion analysis.
        """
        if not results:
            return {
                'dominant_emotion': 'neutral',
                'total_segments': 0,
                'speech_coverage': 0.0
            }
        
        from collections import Counter
        
        emotions = [r['emotion'] for r in results]
        confidences = [r['confidence'] for r in results]
        
        emotion_counts = Counter(emotions)
        dominant = emotion_counts.most_common(1)[0][0]
        
        # Calculate emotion distribution
        total = len(emotions)
        distribution = {e: round(c / total, 3) for e, c in emotion_counts.items()}
        
        # Ensure all emotions are in distribution
        for emotion in STANDARD_EMOTIONS:
            if emotion not in distribution:
                distribution[emotion] = 0.0
        
        return {
            'dominant_emotion': dominant,
            'emotion_distribution': distribution,
            'average_confidence': round(float(np.mean(confidences)), 3),
            'confidence_std': round(float(np.std(confidences)), 3),
            'total_segments': total,
            'total_duration': sum(r.get('duration', 0) for r in results),
            'method': results[0].get('method', 'unknown') if results else 'none'
        }

"""
State-of-the-Art Combined Audio Emotion Analyzer v2.

Integrates speech emotion recognition and music mood analysis into a
comprehensive audio emotion analysis pipeline.

Features:
- Automatic speech vs music detection
- Multi-modal fusion
- Temporal alignment with video
- Confidence-weighted combining
"""

import logging
import numpy as np
from typing import Optional, List, Dict, Tuple
from pathlib import Path

from .audio_extractor_v2 import AudioExtractorV2
from .speech_emotion_v2 import SpeechEmotionRecognizerV2
from .music_mood_v2 import MusicMoodAnalyzerV2

logger = logging.getLogger(__name__)


class AudioEmotionAnalyzerV2:
    """
    State-of-the-art audio emotion analysis combining speech and music.
    
    Pipeline:
    1. Extract audio from video
    2. Detect speech vs music segments
    3. Analyze speech emotions (where speech detected)
    4. Analyze music mood (background/non-speech)
    5. Combine into unified timeline
    6. Optionally fuse with face-based emotions
    """
    
    def __init__(self,
                 speech_segment_duration: float = 3.0,
                 music_segment_duration: float = 5.0,
                 output_dir: Optional[str] = None,
                 use_gpu: bool = False):
        """
        Initialize Audio Emotion Analyzer.
        
        Args:
            speech_segment_duration: Duration for speech segments
            music_segment_duration: Duration for music segments
            output_dir: Directory for extracted audio
            use_gpu: Whether to use GPU for inference
        """
        self.extractor = AudioExtractorV2(output_dir)
        self.speech_analyzer = SpeechEmotionRecognizerV2(use_gpu=use_gpu)
        self.music_analyzer = MusicMoodAnalyzerV2(
            segment_duration=music_segment_duration,
            use_gpu=use_gpu
        )
        
        self.speech_segment_duration = speech_segment_duration
        self.music_segment_duration = music_segment_duration
        
        logger.info("AudioEmotionAnalyzerV2 initialized")
    
    def analyze_video_audio(self, video_path: str,
                           analyze_speech: bool = True,
                           analyze_music: bool = True) -> Dict:
        """
        Extract and analyze audio from video file.
        
        Args:
            video_path: Path to video file
            analyze_speech: Whether to analyze speech emotions
            analyze_music: Whether to analyze music mood
            
        Returns:
            Comprehensive audio analysis results
        """
        logger.info(f"Starting audio analysis for: {video_path}")
        
        # Extract audio
        audio_path = self.extractor.extract_audio(video_path)
        
        if not audio_path:
            logger.warning("No audio extracted from video")
            return self._create_empty_results("No audio track found in video")
        
        # Get audio info
        audio_info = self.extractor.get_audio_info(audio_path)
        
        if audio_info.get('is_silent', False):
            logger.warning("Audio is silent")
            return self._create_empty_results("Audio track is silent")
        
        results = {
            'success': True,
            'audio_path': audio_path,
            'audio_info': audio_info,
            'speech_emotions': [],
            'music_moods': [],
            'combined_timeline': [],
            'speech_summary': None,
            'music_summary': None,
            'overall_summary': None
        }
        
        # Analyze speech emotions
        if analyze_speech:
            logger.info("Analyzing speech emotions...")
            speech_results = self.speech_analyzer.analyze_audio(
                audio_path,
                segment_duration=self.speech_segment_duration
            )
            results['speech_emotions'] = speech_results
            results['speech_summary'] = self.speech_analyzer.get_emotion_summary(speech_results)
            logger.info(f"Found {len(speech_results)} speech emotion segments")
        
        # Analyze music mood
        if analyze_music:
            logger.info("Analyzing music mood...")
            music_results = self.music_analyzer.analyze_audio(audio_path)
            results['music_moods'] = music_results
            results['music_summary'] = self.music_analyzer.get_overall_mood(music_results)
            logger.info(f"Found {len(music_results)} music mood segments")
        
        # Create combined timeline
        results['combined_timeline'] = self._create_combined_timeline(
            results['speech_emotions'],
            results['music_moods'],
            audio_info.get('duration_seconds', 0)
        )
        
        # Generate overall summary
        results['overall_summary'] = self._create_overall_summary(results)
        
        logger.info(f"Audio analysis complete: {len(results['combined_timeline'])} combined segments")
        
        return results
    
    def _create_empty_results(self, error_msg: str) -> Dict:
        """Create empty results dictionary with error message."""
        return {
            'success': False,
            'error': error_msg,
            'audio_path': None,
            'audio_info': None,
            'speech_emotions': [],
            'music_moods': [],
            'combined_timeline': [],
            'speech_summary': None,
            'music_summary': None,
            'overall_summary': None
        }
    
    def _create_combined_timeline(self, speech_emotions: List[Dict],
                                  music_moods: List[Dict],
                                  total_duration: float) -> List[Dict]:
        """
        Create a unified timeline combining speech and music analysis.
        
        Strategy:
        1. Use speech emotion where speech is detected (higher priority)
        2. Use music mood as fallback/supplementary information
        3. Combine when both available with confidence weighting
        """
        if not speech_emotions and not music_moods:
            return []
        
        # Create time-indexed lookups
        speech_by_time = self._create_time_lookup(speech_emotions, resolution=0.5)
        music_by_time = self._create_time_lookup(music_moods, resolution=0.5)
        
        # Get all unique timestamps
        all_times = sorted(set(list(speech_by_time.keys()) + list(music_by_time.keys())))
        
        timeline = []
        
        for t in all_times:
            speech = speech_by_time.get(t)
            music = music_by_time.get(t)
            
            entry = self._combine_modalities(t, speech, music)
            if entry:
                timeline.append(entry)
        
        # Merge adjacent entries with same emotion
        timeline = self._merge_adjacent_entries(timeline)
        
        return timeline
    
    def _create_time_lookup(self, results: List[Dict], resolution: float = 0.5) -> Dict:
        """Create time-indexed lookup for results."""
        lookup = {}
        for r in results:
            # Round to resolution
            t = round(r['timestamp'] / resolution) * resolution
            # Keep highest confidence result for each time slot
            if t not in lookup or r.get('confidence', 0) > lookup[t].get('confidence', 0):
                lookup[t] = r
        return lookup
    
    def _combine_modalities(self, timestamp: float,
                           speech: Optional[Dict],
                           music: Optional[Dict]) -> Optional[Dict]:
        """Combine speech and music analysis at a given timestamp."""
        
        if speech and music:
            # Both available - use confidence-weighted combination
            speech_conf = speech.get('confidence', 0.5)
            music_conf = music.get('confidence', 0.5)
            
            # Prefer speech when confidence is close
            speech_weight = speech_conf * 1.2  # Slight boost for speech
            music_weight = music_conf
            
            total_weight = speech_weight + music_weight
            
            if speech_weight > music_weight:
                primary_source = 'speech'
                primary_emotion = speech['emotion']
                primary_confidence = speech_conf
                secondary_source = 'music'
                secondary_emotion = music['emotion']
                secondary_confidence = music_conf
            else:
                primary_source = 'music'
                primary_emotion = music['emotion']
                primary_confidence = music_conf
                secondary_source = 'speech'
                secondary_emotion = speech['emotion']
                secondary_confidence = speech_conf
            
            # Check agreement
            agree = (speech['emotion'] == music['emotion'])
            
            # Boost confidence if they agree
            combined_confidence = primary_confidence
            if agree:
                combined_confidence = min(0.95, combined_confidence * 1.2)
            
            return {
                'timestamp': round(timestamp, 2),
                'emotion': primary_emotion,
                'confidence': round(combined_confidence, 3),
                'primary_source': primary_source,
                'primary_confidence': round(primary_confidence, 3),
                'secondary_emotion': secondary_emotion,
                'secondary_source': secondary_source,
                'secondary_confidence': round(secondary_confidence, 3),
                'modality_agreement': agree,
                'mood': music.get('mood', 'unknown'),
                'arousal': music.get('arousal'),
                'valence': music.get('valence')
            }
            
        elif speech:
            # Only speech
            return {
                'timestamp': round(timestamp, 2),
                'emotion': speech['emotion'],
                'confidence': round(speech.get('confidence', 0.5), 3),
                'primary_source': 'speech',
                'primary_confidence': round(speech.get('confidence', 0.5), 3),
                'mood': None,
                'arousal': None,
                'valence': None
            }
            
        elif music:
            # Only music
            return {
                'timestamp': round(timestamp, 2),
                'emotion': music['emotion'],
                'confidence': round(music.get('confidence', 0.5), 3),
                'primary_source': 'music',
                'primary_confidence': round(music.get('confidence', 0.5), 3),
                'mood': music.get('mood', 'unknown'),
                'arousal': round(music.get('arousal', 0.5), 3),
                'valence': round(music.get('valence', 0.5), 3)
            }
        
        return None
    
    def _merge_adjacent_entries(self, timeline: List[Dict]) -> List[Dict]:
        """Merge adjacent entries with the same emotion."""
        if len(timeline) < 2:
            return timeline
        
        merged = [timeline[0].copy()]
        merged[0]['end_time'] = merged[0]['timestamp'] + 0.5
        
        for entry in timeline[1:]:
            last = merged[-1]
            
            # Merge if same emotion and close in time
            if (entry['emotion'] == last['emotion'] and 
                entry['timestamp'] - last.get('end_time', last['timestamp']) < 1.0):
                # Extend the segment
                last['end_time'] = entry['timestamp'] + 0.5
                # Update confidence to average
                last['confidence'] = round(
                    (last['confidence'] + entry['confidence']) / 2, 3
                )
            else:
                # Start new segment
                new_entry = entry.copy()
                new_entry['end_time'] = new_entry['timestamp'] + 0.5
                merged.append(new_entry)
        
        # Calculate durations
        for entry in merged:
            entry['duration'] = round(entry['end_time'] - entry['timestamp'], 2)
        
        return merged
    
    def _create_overall_summary(self, results: Dict) -> Dict:
        """Create an overall summary combining all analyses."""
        speech_summary = results.get('speech_summary') or {}
        music_summary = results.get('music_summary') or {}
        combined = results.get('combined_timeline', [])
        
        if not combined:
            return {
                'has_audio': False,
                'dominant_emotion': 'neutral',
                'confidence': 0.0
            }
        
        # Aggregate emotions from combined timeline
        from collections import Counter
        
        emotions = [c['emotion'] for c in combined]
        confidences = [c['confidence'] for c in combined]
        
        emotion_counts = Counter(emotions)
        dominant = emotion_counts.most_common(1)[0][0]
        
        # Calculate weighted confidence
        weighted_conf = sum(
            c['confidence'] for c in combined if c['emotion'] == dominant
        ) / max(1, emotion_counts[dominant])
        
        # Sources breakdown
        sources = Counter(c.get('primary_source', 'unknown') for c in combined)
        
        # Agreement analysis
        agreements = [c.get('modality_agreement') for c in combined if 'modality_agreement' in c]
        agreement_rate = np.mean(agreements) if agreements else None
        
        return {
            'has_audio': True,
            'dominant_emotion': dominant,
            'emotion_distribution': dict(emotion_counts),
            'average_confidence': round(float(np.mean(confidences)), 3),
            'weighted_confidence': round(weighted_conf, 3),
            'total_segments': len(combined),
            'total_duration': sum(c.get('duration', 0) for c in combined),
            'sources_used': dict(sources),
            'speech_segments': len(results.get('speech_emotions', [])),
            'music_segments': len(results.get('music_moods', [])),
            'modality_agreement_rate': round(agreement_rate, 3) if agreement_rate is not None else None,
            'speech_dominant': speech_summary.get('dominant_emotion', 'neutral'),
            'music_dominant': music_summary.get('dominant_emotion', 'neutral'),
            'average_arousal': music_summary.get('average_arousal'),
            'average_valence': music_summary.get('average_valence')
        }
    
    def compare_with_face_emotions(self, audio_results: Dict,
                                   face_timeline: List[Dict]) -> Dict:
        """
        Compare audio-based emotions with face-based emotions.
        
        Args:
            audio_results: Results from analyze_video_audio()
            face_timeline: List of face emotion detections with timestamps
            
        Returns:
            Comparison analysis
        """
        audio_timeline = audio_results.get('combined_timeline', [])
        
        if not audio_timeline or not face_timeline:
            return {
                'comparison_possible': False,
                'reason': 'Missing audio or face timeline'
            }
        
        # Create time-indexed lookups
        audio_by_time = {round(a['timestamp'], 1): a for a in audio_timeline}
        face_by_time = {round(f['timestamp'], 1): f for f in face_timeline}
        
        # Find overlapping timestamps
        audio_times = set(audio_by_time.keys())
        face_times = set(face_by_time.keys())
        overlap_times = audio_times & face_times
        
        if not overlap_times:
            # Try with more tolerance
            matches = []
            for at in audio_times:
                closest_face = min(face_times, key=lambda ft: abs(ft - at), default=None)
                if closest_face and abs(closest_face - at) < 2.0:
                    matches.append((at, closest_face))
        else:
            matches = [(t, t) for t in overlap_times]
        
        if not matches:
            return {
                'comparison_possible': False,
                'reason': 'No overlapping timestamps found'
            }
        
        # Compare emotions at overlapping times
        agreements = []
        comparisons = []
        
        for audio_time, face_time in matches:
            audio_entry = audio_by_time.get(audio_time) or \
                         min(audio_by_time.values(), key=lambda x: abs(x['timestamp'] - audio_time))
            face_entry = face_by_time.get(face_time) or \
                        min(face_by_time.values(), key=lambda x: abs(x['timestamp'] - face_time))
            
            audio_emotion = audio_entry.get('emotion', 'neutral')
            face_emotion = face_entry.get('emotion', 'neutral')
            
            agree = (audio_emotion == face_emotion)
            agreements.append(agree)
            
            comparisons.append({
                'timestamp': audio_time,
                'audio_emotion': audio_emotion,
                'face_emotion': face_emotion,
                'agreement': agree
            })
        
        agreement_rate = np.mean(agreements)
        
        return {
            'comparison_possible': True,
            'total_comparisons': len(comparisons),
            'agreement_rate': round(agreement_rate, 3),
            'agreement_count': sum(agreements),
            'disagreement_count': len(agreements) - sum(agreements),
            'interpretation': self._interpret_agreement(agreement_rate),
            'sample_comparisons': comparisons[:10]  # First 10
        }
    
    def _interpret_agreement(self, rate: float) -> str:
        """Generate interpretation of audio-face agreement."""
        if rate >= 0.8:
            return "Excellent agreement - audio and visual emotions are highly consistent"
        elif rate >= 0.6:
            return "Good agreement - audio and visual emotions mostly align"
        elif rate >= 0.4:
            return "Moderate agreement - some consistency between audio and visual"
        else:
            return "Low agreement - audio and visual emotions differ significantly (may indicate complex/mixed emotions)"

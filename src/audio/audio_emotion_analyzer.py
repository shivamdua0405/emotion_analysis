"""
Combined Audio Emotion Analyzer.
Combines speech emotion and music mood analysis for comprehensive audio emotion detection.
"""

import logging
import numpy as np
from typing import Optional, List, Dict
from pathlib import Path

from .audio_extractor import AudioExtractor
from .speech_emotion import SpeechEmotionAnalyzer
from .music_mood import MusicMoodAnalyzer

logger = logging.getLogger(__name__)


class AudioEmotionAnalyzer:
    """
    Comprehensive audio emotion analyzer.
    
    Combines:
    - Speech emotion recognition (from voice/dialogue)
    - Music mood analysis (from background music)
    - Fallback when no face is detected
    """
    
    def __init__(self, 
                 speech_segment_duration: float = 3.0,
                 music_segment_duration: float = 5.0,
                 output_dir: Optional[str] = None):
        """
        Initialize Audio Emotion Analyzer.
        
        Args:
            speech_segment_duration: Duration for speech analysis segments
            music_segment_duration: Duration for music analysis segments
            output_dir: Directory for extracted audio files
        """
        self.extractor = AudioExtractor(output_dir)
        self.speech_analyzer = SpeechEmotionAnalyzer()
        self.music_analyzer = MusicMoodAnalyzer(music_segment_duration)
        self.speech_segment_duration = speech_segment_duration
        
        logger.info("AudioEmotionAnalyzer initialized")
    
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
            Dictionary containing audio analysis results
        """
        logger.info(f"Starting audio analysis for: {video_path}")
        
        # Extract audio
        audio_path = self.extractor.extract_audio(video_path)
        
        if not audio_path:
            logger.warning("No audio extracted from video")
            return {
                'success': False,
                'error': 'No audio track found in video',
                'speech_emotions': [],
                'music_moods': [],
                'combined_timeline': []
            }
        
        # Get audio info
        audio_info = self.extractor.get_audio_info(audio_path)
        
        results = {
            'success': True,
            'audio_path': audio_path,
            'audio_info': audio_info,
            'speech_emotions': [],
            'music_moods': [],
            'combined_timeline': []
        }
        
        # Analyze speech emotions
        if analyze_speech:
            logger.info("Analyzing speech emotions...")
            speech_results = self.speech_analyzer.analyze_audio(
                audio_path, 
                segment_duration=self.speech_segment_duration
            )
            results['speech_emotions'] = speech_results
            results['speech_summary'] = self._summarize_emotions(speech_results)
        
        # Analyze music mood
        if analyze_music:
            logger.info("Analyzing music mood...")
            music_results = self.music_analyzer.analyze_audio(audio_path)
            results['music_moods'] = music_results
            results['music_summary'] = self.music_analyzer.get_overall_mood(music_results)
        
        # Create combined timeline
        results['combined_timeline'] = self._create_combined_timeline(
            results['speech_emotions'],
            results['music_moods'],
            audio_info['duration_seconds'] if audio_info else 0
        )
        
        logger.info(f"Audio analysis complete: {len(results['speech_emotions'])} speech, "
                   f"{len(results['music_moods'])} music segments")
        
        return results
    
    def _summarize_emotions(self, emotions: List[Dict]) -> Dict:
        """Summarize emotion detections."""
        if not emotions:
            return {'dominant_emotion': 'neutral', 'total_detections': 0}
        
        emotion_counts = {}
        confidences = []
        
        for e in emotions:
            emotion = e.get('emotion', 'neutral')
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            confidences.append(e.get('confidence', 0))
        
        dominant = max(emotion_counts, key=emotion_counts.get)
        
        return {
            'dominant_emotion': dominant,
            'emotion_distribution': emotion_counts,
            'average_confidence': float(np.mean(confidences)),
            'total_detections': len(emotions)
        }
    
    def _create_combined_timeline(self, speech_emotions: List[Dict],
                                  music_moods: List[Dict],
                                  total_duration: float) -> List[Dict]:
        """
        Create combined audio emotion timeline.
        
        Prioritizes speech emotions when available, falls back to music mood.
        """
        timeline = []
        
        # Create time-indexed lookup for speech emotions
        speech_by_time = {}
        for s in speech_emotions:
            t = round(s['timestamp'], 1)
            speech_by_time[t] = s
        
        # Create time-indexed lookup for music moods
        music_by_time = {}
        for m in music_moods:
            t = round(m['timestamp'], 1)
            music_by_time[t] = m
        
        # Get all timestamps
        all_times = sorted(set(list(speech_by_time.keys()) + list(music_by_time.keys())))
        
        for t in all_times:
            speech = speech_by_time.get(t)
            music = music_by_time.get(t)
            
            if speech and music:
                # Both available - combine with preference for speech
                entry = {
                    'timestamp': t,
                    'primary_emotion': speech['emotion'],
                    'primary_source': 'speech',
                    'primary_confidence': speech['confidence'],
                    'secondary_emotion': music['emotion'],
                    'secondary_source': 'music',
                    'secondary_confidence': music['confidence'],
                    'mood': music.get('mood', 'unknown'),
                    'agreement': speech['emotion'] == music['emotion']
                }
            elif speech:
                # Only speech
                entry = {
                    'timestamp': t,
                    'primary_emotion': speech['emotion'],
                    'primary_source': 'speech',
                    'primary_confidence': speech['confidence'],
                    'mood': 'unknown'
                }
            elif music:
                # Only music
                entry = {
                    'timestamp': t,
                    'primary_emotion': music['emotion'],
                    'primary_source': 'music',
                    'primary_confidence': music['confidence'],
                    'mood': music.get('mood', 'unknown')
                }
            else:
                continue
            
            timeline.append(entry)
        
        return timeline
    
    def get_emotion_at_time(self, combined_timeline: List[Dict], 
                           timestamp: float, 
                           tolerance: float = 2.0) -> Optional[Dict]:
        """
        Get audio emotion at a specific timestamp.
        
        Args:
            combined_timeline: Combined audio timeline
            timestamp: Time to query
            tolerance: Time tolerance in seconds
            
        Returns:
            Emotion data at that time, or None
        """
        for entry in combined_timeline:
            if abs(entry['timestamp'] - timestamp) <= tolerance:
                return entry
        return None
    
    def merge_with_face_emotions(self, face_emotions: List[Dict],
                                 audio_timeline: List[Dict]) -> List[Dict]:
        """
        Merge face emotions with audio emotions.
        
        Creates comprehensive timeline showing both face and audio analysis.
        
        Args:
            face_emotions: List of face emotion detections
            audio_timeline: Combined audio timeline
            
        Returns:
            Merged timeline with both sources
        """
        merged = []
        
        # Index audio by timestamp
        audio_by_time = {round(a['timestamp'], 1): a for a in audio_timeline}
        
        # Index face by timestamp  
        face_by_time = {}
        for f in face_emotions:
            t = round(f['timestamp'], 1)
            face_by_time[t] = f
        
        # Get all timestamps
        all_times = sorted(set(list(face_by_time.keys()) + list(audio_by_time.keys())))
        
        for t in all_times:
            face = face_by_time.get(t)
            audio = audio_by_time.get(t)
            
            entry = {
                'timestamp': t,
                'face_emotion': face['emotion'] if face else None,
                'face_confidence': face['confidence'] if face else None,
                'audio_emotion': audio['primary_emotion'] if audio else None,
                'audio_source': audio['primary_source'] if audio else None,
                'audio_confidence': audio['primary_confidence'] if audio else None,
                'mood': audio.get('mood') if audio else None
            }
            
            # Determine combined emotion (face takes priority when available)
            if face:
                entry['combined_emotion'] = face['emotion']
                entry['combined_source'] = 'face'
                entry['combined_confidence'] = face['confidence']
            elif audio:
                entry['combined_emotion'] = audio['primary_emotion']
                entry['combined_source'] = audio['primary_source']
                entry['combined_confidence'] = audio['primary_confidence']
            else:
                entry['combined_emotion'] = 'neutral'
                entry['combined_source'] = 'none'
                entry['combined_confidence'] = 0.0
            
            # Check agreement between face and audio
            if face and audio:
                entry['face_audio_agreement'] = face['emotion'] == audio['primary_emotion']
            
            merged.append(entry)
        
        return merged
    
    def generate_audio_report(self, results: Dict) -> str:
        """Generate a text report of audio analysis."""
        lines = [
            "=" * 50,
            "AUDIO EMOTION ANALYSIS REPORT",
            "=" * 50,
            ""
        ]
        
        if not results.get('success'):
            lines.append(f"Analysis failed: {results.get('error', 'Unknown error')}")
            return "\n".join(lines)
        
        # Audio info
        if results.get('audio_info'):
            info = results['audio_info']
            lines.extend([
                "Audio Information:",
                f"  Duration: {info['duration_seconds']:.1f} seconds",
                f"  Sample Rate: {info['sample_rate']} Hz",
                ""
            ])
        
        # Speech analysis summary
        if results.get('speech_summary'):
            summary = results['speech_summary']
            lines.extend([
                "Speech Emotion Analysis:",
                f"  Dominant Emotion: {summary['dominant_emotion'].upper()}",
                f"  Total Detections: {summary['total_detections']}",
                f"  Average Confidence: {summary.get('average_confidence', 0):.2%}",
            ])
            if summary.get('emotion_distribution'):
                lines.append("  Distribution:")
                for emotion, count in summary['emotion_distribution'].items():
                    lines.append(f"    - {emotion}: {count}")
            lines.append("")
        
        # Music analysis summary
        if results.get('music_summary'):
            summary = results['music_summary']
            lines.extend([
                "Music Mood Analysis:",
                f"  Dominant Mood: {summary['dominant_mood'].upper()}",
                f"  Mapped Emotion: {summary['dominant_emotion']}",
                f"  Average Arousal: {summary.get('average_arousal', 0.5):.2f}",
                f"  Average Valence: {summary.get('average_valence', 0.5):.2f}",
                f"  Total Segments: {summary['total_segments']}",
            ])
            if summary.get('mood_distribution'):
                lines.append("  Mood Distribution:")
                for mood, count in summary['mood_distribution'].items():
                    lines.append(f"    - {mood}: {count}")
            lines.append("")
        
        # Combined timeline summary
        if results.get('combined_timeline'):
            timeline = results['combined_timeline']
            lines.extend([
                "Combined Audio Timeline:",
                f"  Total Entries: {len(timeline)}",
            ])
            
            # Count by source
            sources = {}
            for entry in timeline:
                src = entry.get('primary_source', 'unknown')
                sources[src] = sources.get(src, 0) + 1
            
            lines.append("  By Source:")
            for src, count in sources.items():
                lines.append(f"    - {src}: {count}")
            
            # Agreement rate
            agreements = [e for e in timeline if e.get('agreement')]
            both_sources = [e for e in timeline if 'secondary_source' in e]
            if both_sources:
                agreement_rate = len(agreements) / len(both_sources)
                lines.append(f"  Speech-Music Agreement: {agreement_rate:.1%}")
        
        lines.extend(["", "=" * 50])
        
        return "\n".join(lines)

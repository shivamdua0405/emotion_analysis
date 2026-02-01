"""
Timeline builder for creating emotion segments from frame-by-frame analysis.
Smooths emotions over time and creates timestamp ranges.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimelineBuilder:
    """Builds emotion timeline with smoothing and segmentation."""
    
    def __init__(self, smoothing_window_seconds=3, min_segment_duration=1):
        """
        Initialize timeline builder.
        
        Args:
            smoothing_window_seconds: Window size for emotion smoothing (default: 3s)
            min_segment_duration: Minimum duration for an emotion segment in seconds
        """
        self.smoothing_window = smoothing_window_seconds
        self.min_segment_duration = min_segment_duration
        logger.info(f"TimelineBuilder initialized - smoothing: {smoothing_window_seconds}s, "
                   f"min segment: {min_segment_duration}s")
    
    def smooth_emotions(self, emotion_data: List[Dict], fps: float) -> List[Dict]:
        """
        Apply majority voting smoothing over time windows.
        
        Args:
            emotion_data: List of emotion detections with timestamps
                         Each dict contains: timestamp, emotion, confidence
            fps: Sampling frames per second
            
        Returns:
            Smoothed emotion data
        """
        if not emotion_data:
            return []
        
        # Calculate window size in frames
        window_frames = int(self.smoothing_window * fps)
        if window_frames < 1:
            window_frames = 1
        
        smoothed_data = []
        
        for i, data in enumerate(emotion_data):
            # Get window of emotions around current frame
            start_idx = max(0, i - window_frames // 2)
            end_idx = min(len(emotion_data), i + window_frames // 2 + 1)
            
            window_emotions = [emotion_data[j]['emotion'] for j in range(start_idx, end_idx)]
            
            # Majority voting
            emotion_counts = Counter(window_emotions)
            smoothed_emotion = emotion_counts.most_common(1)[0][0]
            
            smoothed_data.append({
                'timestamp': data['timestamp'],
                'emotion': smoothed_emotion,
                'confidence': data['confidence'],
                'original_emotion': data['emotion']
            })
        
        logger.info(f"Smoothed {len(emotion_data)} emotion detections")
        return smoothed_data
    
    def create_segments(self, smoothed_data: List[Dict], default_step_seconds: Optional[float] = None) -> List[Dict]:
        """
        Create emotion segments from smoothed data.
        Groups consecutive frames with same emotion into segments.
        
        Args:
            smoothed_data: Smoothed emotion data
            
        Returns:
            List of emotion segments with start/end timestamps
            Each segment: {emotion, start_time, end_time, duration, avg_confidence}
        """
        if not smoothed_data:
            return []

        # Infer a reasonable time step from timestamps (helps avoid 0-duration segments).
        step_seconds = 0.0
        if len(smoothed_data) >= 2:
            timestamps = np.array([d['timestamp'] for d in smoothed_data], dtype=float)
            diffs = np.diff(timestamps)
            diffs = diffs[diffs > 1e-9]
            if diffs.size > 0:
                step_seconds = float(np.median(diffs))
        if step_seconds <= 0.0 and default_step_seconds is not None:
            step_seconds = float(default_step_seconds)
        
        segments = []
        current_emotion = smoothed_data[0]['emotion']
        start_time = smoothed_data[0]['timestamp']
        confidences = [smoothed_data[0]['confidence']]
        
        for i in range(1, len(smoothed_data)):
            data = smoothed_data[i]
            
            if data['emotion'] == current_emotion:
                # Continue current segment
                confidences.append(data['confidence'])
            else:
                # End current segment and start new one
                # Use the boundary at the current timestamp (i.e., segment lasts until emotion changes).
                end_time = data['timestamp']
                duration = end_time - start_time
                
                # Only add segment if it meets minimum duration
                if duration >= self.min_segment_duration:
                    segments.append({
                        'emotion': current_emotion,
                        'start_time': start_time,
                        'end_time': end_time,
                        'duration': duration,
                        'avg_confidence': np.mean(confidences)
                    })
                
                # Start new segment
                current_emotion = data['emotion']
                start_time = data['timestamp']
                confidences = [data['confidence']]
        
        # Add final segment
        end_time = smoothed_data[-1]['timestamp'] + step_seconds
        duration = end_time - start_time
        if duration >= self.min_segment_duration:
            segments.append({
                'emotion': current_emotion,
                'start_time': start_time,
                'end_time': end_time,
                'duration': duration,
                'avg_confidence': np.mean(confidences)
            })
        
        logger.info(f"Created {len(segments)} emotion segments")
        return segments
    
    def format_timestamp(self, seconds: float) -> str:
        """
        Format seconds into MM:SS or HH:MM:SS format.
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted timestamp string
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes:02d}:{secs:02d}"
    
    def generate_timeline_report(self, segments: List[Dict]) -> str:
        """
        Generate human-readable timeline report.
        
        Args:
            segments: List of emotion segments
            
        Returns:
            Formatted timeline report string
        """
        if not segments:
            return "No emotion segments detected."
        
        report_lines = ["Emotion Timeline Report", "=" * 60]
        
        for i, segment in enumerate(segments, 1):
            start = self.format_timestamp(segment['start_time'])
            end = self.format_timestamp(segment['end_time'])
            emotion = segment['emotion'].capitalize()
            confidence = segment['avg_confidence']
            
            line = f"{i}. {start} - {end}: {emotion} (confidence: {confidence:.2f})"
            report_lines.append(line)
        
        report_lines.append("=" * 60)
        report_lines.append(f"Total segments: {len(segments)}")
        
        return "\n".join(report_lines)
    
    def export_to_dict(self, segments: List[Dict]) -> Dict:
        """
        Export timeline to dictionary format for JSON serialization.
        
        Args:
            segments: List of emotion segments
            
        Returns:
            Dictionary with formatted timeline data
        """
        return {
            'total_segments': len(segments),
            'segments': [
                {
                    'emotion': str(seg['emotion']),
                    'start_time': self.format_timestamp(seg['start_time']),
                    'end_time': self.format_timestamp(seg['end_time']),
                    'start_seconds': float(round(seg['start_time'], 2)),
                    'end_seconds': float(round(seg['end_time'], 2)),
                    'duration_seconds': float(round(seg['duration'], 2)),
                    'confidence': float(round(seg['avg_confidence'], 3))
                }
                for seg in segments
            ]
        }
    
    def export_to_dataframe(self, segments: List[Dict]) -> pd.DataFrame:
        """
        Export timeline to pandas DataFrame.
        
        Args:
            segments: List of emotion segments
            
        Returns:
            DataFrame with timeline data
        """
        df_data = []
        for seg in segments:
            df_data.append({
                'emotion': seg['emotion'],
                'start_time': self.format_timestamp(seg['start_time']),
                'end_time': self.format_timestamp(seg['end_time']),
                'start_seconds': seg['start_time'],
                'end_seconds': seg['end_time'],
                'duration': seg['duration'],
                'confidence': seg['avg_confidence']
            })
        
        return pd.DataFrame(df_data)

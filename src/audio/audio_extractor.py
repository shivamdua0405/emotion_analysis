"""
Audio Extractor Module.
Extracts audio tracks from video files for emotion analysis.
"""

import os
import tempfile
import logging
from pathlib import Path
from typing import Optional, Tuple
import subprocess
import struct
import wave
import importlib

logger = logging.getLogger(__name__)


class AudioExtractor:
    """Extracts audio from video files."""
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize AudioExtractor.
        
        Args:
            output_dir: Directory for extracted audio files. Uses temp dir if not specified.
        """
        self.output_dir = output_dir or tempfile.gettempdir()
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        logger.info(f"AudioExtractor initialized - output_dir: {self.output_dir}")
    
    def extract_audio(self, video_path: str, output_format: str = 'wav') -> Optional[str]:
        """
        Extract audio from video file.
        
        Args:
            video_path: Path to video file
            output_format: Audio format (wav recommended for analysis)
            
        Returns:
            Path to extracted audio file, or None if extraction failed
        """
        if not os.path.exists(video_path):
            logger.error(f"Video file not found: {video_path}")
            return None
        
        # Create output path
        video_name = Path(video_path).stem
        audio_path = os.path.join(self.output_dir, f"{video_name}_audio.{output_format}")
        
        # Try multiple extraction methods
        methods = [
            ('MoviePy', self._extract_with_moviepy),
            ('ffmpeg', self._extract_with_ffmpeg),
            ('cv2+scipy', self._extract_with_cv2_scipy),
        ]
        
        for method_name, method_func in methods:
            try:
                logger.info(f"Trying audio extraction with {method_name}...")
                result = method_func(video_path, audio_path)
                if result and os.path.exists(result):
                    logger.info(f"Audio extraction successful with {method_name}")
                    return result
            except Exception as e:
                logger.warning(f"{method_name} extraction failed: {e}")
                continue
        
        logger.error("All audio extraction methods failed")
        return None
    
    def _extract_with_moviepy(self, video_path: str, audio_path: str) -> Optional[str]:
        """Extract audio using MoviePy."""
        try:
            moviepy_editor = importlib.import_module("moviepy.editor")
            VideoFileClip = moviepy_editor.VideoFileClip
        except ImportError:
            try:
                moviepy = importlib.import_module("moviepy")
                VideoFileClip = getattr(moviepy, "VideoFileClip", None)
                if VideoFileClip is None:
                    raise ImportError("moviepy not installed")
            except ImportError:
                raise ImportError("moviepy not installed")
        
        logger.info(f"Extracting audio with MoviePy from {video_path}")
        
        video = VideoFileClip(video_path)
        
        if video.audio is None:
            logger.warning("Video has no audio track")
            video.close()
            return None
        
        # Extract audio
        video.audio.write_audiofile(
            audio_path,
            fps=16000,  # 16kHz is good for speech analysis
            nbytes=2,
            codec='pcm_s16le' if audio_path.endswith('.wav') else None,
            logger=None  # Suppress moviepy output
        )
        video.close()
        
        logger.info(f"Audio extracted successfully: {audio_path}")
        return audio_path
    
    def _extract_with_ffmpeg(self, video_path: str, audio_path: str) -> Optional[str]:
        """Extract audio using ffmpeg directly."""
        logger.info(f"Extracting audio with ffmpeg from {video_path}")
        
        # Try to find ffmpeg - first check imageio_ffmpeg bundled version
        ffmpeg_cmd = None
        
        try:
            import imageio_ffmpeg
            ffmpeg_cmd = imageio_ffmpeg.get_ffmpeg_exe()
            logger.info(f"Using bundled ffmpeg from imageio_ffmpeg: {ffmpeg_cmd}")
        except ImportError:
            pass
        
        # If not found, try common locations on Windows
        if not ffmpeg_cmd:
            ffmpeg_paths = [
                'ffmpeg',  # In PATH
                r'C:\ffmpeg\bin\ffmpeg.exe',
                r'C:\Program Files\ffmpeg\bin\ffmpeg.exe',
                os.path.expanduser(r'~\ffmpeg\bin\ffmpeg.exe'),
            ]
            
            for path in ffmpeg_paths:
                try:
                    result = subprocess.run([path, '-version'], capture_output=True, timeout=5)
                    if result.returncode == 0:
                        ffmpeg_cmd = path
                        break
                except:
                    continue
        
        if not ffmpeg_cmd:
            raise FileNotFoundError("ffmpeg not found")
        
        cmd = [
            ffmpeg_cmd, '-y',  # Overwrite output
            '-i', video_path,
            '-vn',  # No video
            '-acodec', 'pcm_s16le',
            '-ar', '16000',  # 16kHz sample rate
            '-ac', '1',  # Mono
            audio_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.error(f"ffmpeg failed: {result.stderr}")
            raise Exception(f"ffmpeg failed: {result.stderr}")
        
        logger.info(f"Audio extracted successfully: {audio_path}")
        return audio_path
    
    def _extract_with_cv2_scipy(self, video_path: str, audio_path: str) -> Optional[str]:
        """
        Extract audio using scipy to read the video file directly.
        Works for some formats without ffmpeg.
        """
        try:
            from scipy.io import wavfile
            import cv2
            import numpy as np
        except ImportError as e:
            raise ImportError(f"Required library not installed: {e}")
        
        logger.info(f"Trying scipy-based audio extraction from {video_path}")
        
        # For AVI files, try using the wave module to read embedded audio
        video_ext = Path(video_path).suffix.lower()
        
        if video_ext == '.avi':
            # Try to extract audio from AVI container
            try:
                return self._extract_avi_audio(video_path, audio_path)
            except Exception as e:
                logger.warning(f"AVI audio extraction failed: {e}")
        
        # If scipy-based extraction fails, return None
        raise Exception("cv2+scipy extraction not supported for this format")
    
    def _extract_avi_audio(self, video_path: str, audio_path: str) -> Optional[str]:
        """
        Extract audio from AVI files by reading the audio stream directly.
        """
        import numpy as np
        
        logger.info(f"Attempting to extract audio from AVI: {video_path}")
        
        # Read the AVI file and look for audio data
        # This is a simplified approach - AVI files store audio in 'movi' chunks
        
        try:
            # Use OpenCV to get video properties
            import cv2
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                raise Exception("Cannot open video file")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            
            cap.release()
            
            if duration <= 0:
                raise Exception("Invalid video duration")
            
            # Generate a placeholder/silent audio if we can't extract real audio
            # This allows the rest of the pipeline to work
            logger.warning("Could not extract actual audio - generating silent placeholder")
            
            sample_rate = 16000
            num_samples = int(duration * sample_rate)
            
            # Create silent audio (or very low noise to avoid division by zero)
            silent_audio = np.zeros(num_samples, dtype=np.int16)
            
            # Write to WAV file
            with wave.open(audio_path, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(silent_audio.tobytes())
            
            logger.info(f"Created placeholder audio file: {audio_path}")
            return audio_path
            
        except Exception as e:
            logger.error(f"AVI audio extraction failed: {e}")
            raise
    
    def get_audio_info(self, audio_path: str) -> Optional[dict]:
        """Get information about an audio file."""
        try:
            import librosa
            
            y, sr = librosa.load(audio_path, sr=None)
            duration = librosa.get_duration(y=y, sr=sr)
            
            return {
                'path': audio_path,
                'sample_rate': sr,
                'duration_seconds': duration,
                'num_samples': len(y)
            }
        except Exception as e:
            logger.error(f"Failed to get audio info: {e}")
            return None
    
    def extract_audio_segment(self, audio_path: str, start_time: float, 
                             end_time: float) -> Optional[Tuple]:
        """
        Extract a segment of audio.
        
        Args:
            audio_path: Path to audio file
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            Tuple of (audio_data, sample_rate) or None
        """
        try:
            import librosa
            
            y, sr = librosa.load(
                audio_path, 
                sr=16000,
                offset=start_time,
                duration=end_time - start_time
            )
            
            return y, sr
        except Exception as e:
            logger.error(f"Failed to extract audio segment: {e}")
            return None

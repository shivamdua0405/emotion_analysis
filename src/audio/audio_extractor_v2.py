"""
State-of-the-Art Audio Extractor v2.

Robust audio extraction with multiple fallback methods and better error handling.
"""

import os
import tempfile
import logging
from pathlib import Path
from typing import Optional, Dict
import subprocess
import shutil

logger = logging.getLogger(__name__)


class AudioExtractorV2:
    """
    Robust audio extraction from video files.
    
    Features:
    - Multiple extraction methods with automatic fallback
    - Audio quality analysis
    - Support for various video formats
    - Proper cleanup of temporary files
    """
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize AudioExtractor.
        
        Args:
            output_dir: Directory for extracted audio files
        """
        self.output_dir = output_dir or tempfile.gettempdir()
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Find ffmpeg
        self.ffmpeg_path = self._find_ffmpeg()
        
        logger.info(f"AudioExtractorV2 initialized - output: {self.output_dir}")
        if self.ffmpeg_path:
            logger.info(f"FFmpeg found at: {self.ffmpeg_path}")
    
    def _find_ffmpeg(self) -> Optional[str]:
        """Find ffmpeg executable."""
        # 1. Try imageio_ffmpeg (bundled)
        try:
            import imageio_ffmpeg
            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
            if os.path.exists(ffmpeg_path):
                return ffmpeg_path
        except ImportError:
            pass
        
        # 2. Try system ffmpeg
        ffmpeg_name = 'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg'
        system_ffmpeg = shutil.which(ffmpeg_name)
        if system_ffmpeg:
            return system_ffmpeg
        
        # 3. Try common Windows locations
        if os.name == 'nt':
            common_paths = [
                r'C:\ffmpeg\bin\ffmpeg.exe',
                r'C:\Program Files\ffmpeg\bin\ffmpeg.exe',
                os.path.expanduser(r'~\ffmpeg\bin\ffmpeg.exe'),
            ]
            for path in common_paths:
                if os.path.exists(path):
                    return path
        
        return None
    
    def extract_audio(self, video_path: str, 
                     target_sr: int = 16000,
                     mono: bool = True) -> Optional[str]:
        """
        Extract audio from video file.
        
        Args:
            video_path: Path to video file
            target_sr: Target sample rate (16000 for speech, 22050 for music)
            mono: Convert to mono
            
        Returns:
            Path to extracted audio file, or None if failed
        """
        if not os.path.exists(video_path):
            logger.error(f"Video file not found: {video_path}")
            return None
        
        # Create output path
        video_name = Path(video_path).stem
        audio_path = os.path.join(self.output_dir, f"{video_name}_audio.wav")
        
        # Try extraction methods in order of preference
        methods = [
            ("FFmpeg", lambda: self._extract_with_ffmpeg(video_path, audio_path, target_sr, mono)),
            ("MoviePy", lambda: self._extract_with_moviepy(video_path, audio_path, target_sr, mono)),
            ("pydub", lambda: self._extract_with_pydub(video_path, audio_path, target_sr, mono)),
        ]
        
        for method_name, method_func in methods:
            try:
                logger.info(f"Trying audio extraction with {method_name}...")
                result = method_func()
                
                if result and os.path.exists(result):
                    # Verify the extracted audio
                    if self._verify_audio(result):
                        logger.info(f"✓ Audio extraction successful with {method_name}")
                        return result
                    else:
                        logger.warning(f"{method_name} produced invalid audio")
                        
            except Exception as e:
                logger.warning(f"{method_name} failed: {e}")
                continue
        
        logger.error("All audio extraction methods failed")
        return None
    
    def _extract_with_ffmpeg(self, video_path: str, audio_path: str,
                            target_sr: int, mono: bool) -> Optional[str]:
        """Extract using ffmpeg (most reliable)."""
        if not self.ffmpeg_path:
            raise RuntimeError("FFmpeg not found")
        
        channels = '1' if mono else '2'
        
        cmd = [
            self.ffmpeg_path, '-y',
            '-i', video_path,
            '-vn',  # No video
            '-acodec', 'pcm_s16le',  # 16-bit PCM WAV
            '-ar', str(target_sr),
            '-ac', channels,
            audio_path
        ]
        
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        if result.returncode == 0 and os.path.exists(audio_path):
            return audio_path
        
        # Check for "no audio stream" error
        if "does not contain any stream" in result.stderr.lower() or \
           "no audio" in result.stderr.lower():
            logger.warning("Video has no audio track")
            return None
        
        raise RuntimeError(f"FFmpeg error: {result.stderr[:500]}")
    
    def _extract_with_moviepy(self, video_path: str, audio_path: str,
                             target_sr: int, mono: bool) -> Optional[str]:
        """Extract using MoviePy."""
        try:
            from moviepy.editor import VideoFileClip # type: ignore
        except ImportError:
            try:
                from moviepy import VideoFileClip
            except ImportError:
                raise ImportError("moviepy not installed")
        
        video = None
        try:
            video = VideoFileClip(video_path)
            
            if video.audio is None:
                logger.warning("Video has no audio track")
                return None
            
            video.audio.write_audiofile(
                audio_path,
                fps=target_sr,
                nbytes=2,
                codec='pcm_s16le',
                ffmpeg_params=['-ac', '1'] if mono else None,
                logger=None
            )
            
            return audio_path
            
        finally:
            if video:
                video.close()
    
    def _extract_with_pydub(self, video_path: str, audio_path: str,
                           target_sr: int, mono: bool) -> Optional[str]:
        """Extract using pydub (requires ffmpeg)."""
        try:
            from pydub import AudioSegment
        except ImportError:
            raise ImportError("pydub not installed")
        
        # pydub can read video files directly if ffmpeg is available
        audio = AudioSegment.from_file(video_path)
        
        # Convert parameters
        audio = audio.set_frame_rate(target_sr)
        if mono:
            audio = audio.set_channels(1)
        
        audio.export(audio_path, format='wav')
        
        return audio_path
    
    def _verify_audio(self, audio_path: str) -> bool:
        """Verify extracted audio is valid and non-empty."""
        try:
            import wave
            
            with wave.open(audio_path, 'rb') as wf:
                n_frames = wf.getnframes()
                sample_rate = wf.getframerate()
                duration = n_frames / sample_rate
                
                if duration < 0.1:  # Less than 100ms
                    logger.warning(f"Audio too short: {duration:.2f}s")
                    return False
                
                logger.info(f"Audio verified: {duration:.1f}s @ {sample_rate}Hz")
                return True
                
        except Exception as e:
            logger.warning(f"Audio verification failed: {e}")
            return False
    
    def get_audio_info(self, audio_path: str) -> Dict:
        """Get detailed audio file information."""
        if not os.path.exists(audio_path):
            return {'error': 'File not found'}
        
        try:
            import librosa
            
            y, sr = librosa.load(audio_path, sr=None, mono=False)
            
            # Determine channels
            if len(y.shape) == 1:
                channels = 1
                duration = len(y) / sr
            else:
                channels = y.shape[0]
                duration = y.shape[1] / sr
            
            # Calculate audio statistics
            y_mono = y if len(y.shape) == 1 else y.mean(axis=0)
            rms = float(np.sqrt(np.mean(y_mono**2)))
            peak = float(np.max(np.abs(y_mono)))
            
            return {
                'sample_rate': sr,
                'channels': channels,
                'duration_seconds': round(duration, 2),
                'rms_level': round(rms, 4),
                'peak_level': round(peak, 4),
                'file_size_mb': round(os.path.getsize(audio_path) / (1024 * 1024), 2),
                'is_silent': rms < 0.001
            }
            
        except ImportError:
            # Fallback to wave module
            import wave
            
            with wave.open(audio_path, 'rb') as wf:
                return {
                    'sample_rate': wf.getframerate(),
                    'channels': wf.getnchannels(),
                    'duration_seconds': round(wf.getnframes() / wf.getframerate(), 2),
                    'file_size_mb': round(os.path.getsize(audio_path) / (1024 * 1024), 2)
                }
        except Exception as e:
            return {'error': str(e)}


# Import numpy for audio info
import numpy as np

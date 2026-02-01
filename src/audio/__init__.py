# Audio Emotion Analysis Module

# Legacy v1 modules (kept for backward compatibility)
from .audio_extractor import AudioExtractor
from .speech_emotion import SpeechEmotionAnalyzer
from .music_mood import MusicMoodAnalyzer
from .audio_emotion_analyzer import AudioEmotionAnalyzer

# State-of-the-art v2 modules (recommended)
from .audio_extractor_v2 import AudioExtractorV2
from .speech_emotion_v2 import SpeechEmotionRecognizerV2
from .music_mood_v2 import MusicMoodAnalyzerV2
from .audio_emotion_analyzer_v2 import AudioEmotionAnalyzerV2

# Default to v2 for new code
__all__ = [
    # V2 (recommended)
    'AudioExtractorV2',
    'SpeechEmotionRecognizerV2', 
    'MusicMoodAnalyzerV2',
    'AudioEmotionAnalyzerV2',
    # V1 (legacy)
    'AudioExtractor',
    'SpeechEmotionAnalyzer',
    'MusicMoodAnalyzer',
    'AudioEmotionAnalyzer',
]

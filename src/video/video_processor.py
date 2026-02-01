"""
Video processing module for efficient frame extraction and batch processing.
Optimized for CPU-based processing with frame sampling.
"""

import cv2
import numpy as np
from typing import List, Dict, Callable, Optional, Tuple
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoProcessor:
    """Handles video loading, frame extraction, and batch processing."""
    
    def __init__(self, sample_fps=2, batch_size=32):
        """
        Initialize video processor.
        
        Args:
            sample_fps: Frames per second to sample (default: 2)
                       Processing every 15th frame at 30fps = 2fps
            batch_size: Number of frames to process in a batch
        """
        self.sample_fps = sample_fps
        self.batch_size = batch_size
        logger.info(f"VideoProcessor initialized - sample_fps: {sample_fps}, batch_size: {batch_size}")
    
    def get_video_info(self, video_path: str) -> Dict:
        """
        Extract video metadata.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing video properties:
            - fps, width, height, total_frames, duration_seconds
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        cap.release()
        
        info = {
            'fps': fps,
            'width': width,
            'height': height,
            'total_frames': total_frames,
            'duration_seconds': duration
        }
        
        logger.info(f"Video info: {width}x{height}, {fps} fps, {duration:.2f}s ({total_frames} frames)")
        return info
    
    def process_video(self, video_path: str, 
                     frame_callback: Callable[[np.ndarray, int, float], Dict],
                     progress_callback: Optional[Callable[[int, int], None]] = None) -> List[Dict]:
        """
        Process video frame by frame with sampling.
        
        Args:
            video_path: Path to video file
            frame_callback: Function to process each frame
                           Signature: callback(frame, frame_number, timestamp) -> result_dict
            progress_callback: Optional callback for progress updates
                             Signature: callback(current_frame, total_frames)
            
        Returns:
            List of results from frame_callback for each processed frame
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate frame interval for sampling
        frame_interval = max(1, int(fps / self.sample_fps))
        
        logger.info(f"Processing video - sampling every {frame_interval} frames")
        logger.info(f"Estimated frames to process: {total_frames // frame_interval}")
        
        results = []
        frame_count = 0
        
        # Progress bar
        pbar = tqdm(total=total_frames, desc="Processing video", unit="frames")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Process only sampled frames
            if frame_count % frame_interval == 0:
                timestamp = frame_count / fps
                
                # Call processing callback
                result = frame_callback(frame, frame_count, timestamp)
                
                if result is not None:
                    results.append(result)
            
            frame_count += 1
            pbar.update(1)
            
            # Progress callback
            if progress_callback and frame_count % 100 == 0:
                progress_callback(frame_count, total_frames)
        
        pbar.close()
        cap.release()
        
        logger.info(f"Processed {len(results)} frames out of {total_frames} total frames")
        return results
    
    def extract_frame_at_timestamp(self, video_path: str, timestamp_seconds: float) -> Optional[np.ndarray]:
        """
        Extract a specific frame at given timestamp.
        
        Args:
            video_path: Path to video file
            timestamp_seconds: Timestamp in seconds
            
        Returns:
            Frame as numpy array, or None if failed
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_number = int(timestamp_seconds * fps)
        
        # Seek to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        
        cap.release()
        
        return frame if ret else None
    
    def batch_process_frames(self, frames: List[np.ndarray], 
                            batch_callback: Callable[[List[np.ndarray]], List[Dict]]) -> List[Dict]:
        """
        Process frames in batches for efficiency.
        
        Args:
            frames: List of frames to process
            batch_callback: Function to process batch of frames
                          Signature: callback(frames_batch) -> results_list
            
        Returns:
            Combined results from all batches
        """
        all_results = []
        
        for i in range(0, len(frames), self.batch_size):
            batch = frames[i:i + self.batch_size]
            batch_results = batch_callback(batch)
            all_results.extend(batch_results)
        
        return all_results
    
    def save_frame(self, frame: np.ndarray, output_path: str) -> bool:
        """
        Save a frame to disk.
        
        Args:
            frame: Frame to save
            output_path: Output file path
            
        Returns:
            True if successful
        """
        try:
            cv2.imwrite(output_path, frame)
            return True
        except Exception as e:
            logger.error(f"Failed to save frame: {e}")
            return False
    
    def create_summary_video(self, video_path: str, segments: List[Dict], 
                            output_path: str, annotate_emotions: bool = True):
        """
        Create a summary video with emotion annotations.
        
        Args:
            video_path: Input video path
            segments: Emotion segments from timeline
            output_path: Output video path
            annotate_emotions: Whether to draw emotion labels
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if annotate_emotions:
                timestamp = frame_count / fps
                
                # Find current emotion segment
                current_emotion = None
                for seg in segments:
                    if seg['start_seconds'] <= timestamp <= seg['end_seconds']:
                        current_emotion = seg['emotion']
                        break
                
                if current_emotion:
                    # Draw emotion label
                    cv2.putText(
                        frame, f"Emotion: {current_emotion}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (0, 255, 0), 2
                    )
            
            out.write(frame)
            frame_count += 1
        
        cap.release()
        out.release()
        
        logger.info(f"Summary video saved to {output_path}")

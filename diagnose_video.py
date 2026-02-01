"""
Diagnostic script to analyze what's happening with emotion detection.
This will save annotated frames so you can see exactly what the model sees.
"""

import cv2
import os
import numpy as np
from pathlib import Path

from src.detection.character_selector import CharacterSelector
from src.detection.face_detector import FaceDetector
from src.tracking.face_tracker import FaceTracker
from src.emotion.emotion_analyzer import EmotionAnalyzer
from src.video.video_processor import VideoProcessor


def diagnose_video(video_path: str, output_dir: str = "data/diagnosis"):
    """
    Run diagnosis on video and save annotated frames.
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"=== Video Emotion Diagnosis ===")
    print(f"Video: {video_path}")
    print(f"Output: {output_dir}")
    print()
    
    # Initialize components
    video_processor = VideoProcessor(sample_fps=2)
    character_selector = CharacterSelector(detector_backend='opencv', scene_duration_seconds=10)
    face_detector = FaceDetector(detector_backend='opencv', enforce_detection=False)
    face_tracker = FaceTracker(distance_threshold=0.6)
    emotion_analyzer = EmotionAnalyzer(confidence_threshold=0.1)  # Lower threshold to see all predictions
    
    # Get video info
    video_info = video_processor.get_video_info(video_path)
    print(f"Video duration: {video_info['duration_seconds']:.1f}s")
    print(f"Total frames: {video_info['total_frames']}")
    print()
    
    # Step 1: Select main character
    print("Step 1: Selecting main character...")
    main_character = character_selector.select_main_character(video_path, sample_fps=2)
    
    if not main_character:
        print("ERROR: Failed to detect main character!")
        return
    
    # Save the reference face
    ref_frame = main_character['reference_frame'].copy()
    fa = main_character['facial_area']
    cv2.rectangle(ref_frame, (fa['x'], fa['y']), (fa['x']+fa['w'], fa['y']+fa['h']), (0, 255, 0), 3)
    cv2.putText(ref_frame, "REFERENCE CHARACTER", (fa['x'], fa['y']-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imwrite(str(output_path / "00_reference_character.jpg"), ref_frame)
    print(f"  Saved reference character image")
    print(f"  Face area: {fa['w']}x{fa['h']} at ({fa['x']}, {fa['y']})")
    print()
    
    # Step 2: Set up tracking
    print("Step 2: Setting up character tracking...")
    success = face_tracker.set_reference_encoding(
        main_character['reference_frame'],
        main_character['facial_area']
    )
    if not success:
        print("ERROR: Failed to create reference encoding!")
        return
    print("  Reference encoding set successfully")
    print()
    
    # Step 3: Process video and collect detailed results
    print("Step 3: Processing video frames...")
    print("-" * 80)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(fps / 2))  # Sample at 2 fps
    
    results = []
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process only sampled frames
        if frame_count % frame_interval == 0:
            timestamp = frame_count / fps
            
            # Detect all faces in frame
            faces = face_detector.detect_faces(frame)
            
            # Track main character
            matched_face = face_tracker.track_in_frame(frame, faces)
            
            # Prepare annotated frame
            annotated = frame.copy()
            
            # Draw all detected faces in blue
            for face in faces:
                fa = face.get('facial_area', {})
                if fa:
                    cv2.rectangle(annotated, (fa['x'], fa['y']), 
                                (fa['x']+fa['w'], fa['y']+fa['h']), (255, 0, 0), 2)
            
            # If matched, analyze emotion and draw in green
            emotion_result = None
            if matched_face:
                fa = matched_face['facial_area']
                cv2.rectangle(annotated, (fa['x'], fa['y']), 
                            (fa['x']+fa['w'], fa['y']+fa['h']), (0, 255, 0), 3)
                
                # Analyze emotion
                emotion_result = emotion_analyzer.analyze_face(frame, fa)
                
                if emotion_result:
                    # Draw emotion info
                    emotion = emotion_result['dominant_emotion']
                    conf = emotion_result['confidence']
                    probs = emotion_result['emotion_probabilities']
                    
                    # Draw main label
                    label = f"{emotion.upper()}: {conf:.0%}"
                    cv2.putText(annotated, label, (fa['x'], fa['y']-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Draw all emotion probabilities on side
                    y_offset = 30
                    cv2.putText(annotated, f"Time: {timestamp:.1f}s", (10, y_offset), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    y_offset += 30
                    
                    # Sort emotions by probability
                    sorted_emotions = sorted(probs.items(), key=lambda x: x[1], reverse=True)
                    for emo, prob in sorted_emotions:
                        color = (0, 255, 0) if emo == emotion else (200, 200, 200)
                        cv2.putText(annotated, f"{emo}: {prob:.1%}", (10, y_offset), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        y_offset += 25
                    
                    results.append({
                        'timestamp': timestamp,
                        'emotion': emotion,
                        'confidence': conf,
                        'all_probs': probs,
                        'tracking_conf': matched_face.get('tracking_confidence', 0)
                    })
                    
                    print(f"  {timestamp:5.1f}s | {emotion:8s} ({conf:.0%}) | "
                          f"happy={probs.get('happy',0):.0%} fear={probs.get('fear',0):.0%} "
                          f"neutral={probs.get('neutral',0):.0%} | track_conf={matched_face.get('tracking_confidence', 0):.2f}")
            else:
                cv2.putText(annotated, f"Time: {timestamp:.1f}s - NO MATCH", (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                print(f"  {timestamp:5.1f}s | NO FACE MATCHED (detected {len(faces)} faces)")
            
            # Save every 5th processed frame (or all if few)
            if saved_count < 20 or frame_count % (frame_interval * 5) == 0:
                frame_filename = f"{saved_count+1:02d}_frame_{timestamp:.1f}s.jpg"
                cv2.imwrite(str(output_path / frame_filename), annotated)
                saved_count += 1
        
        frame_count += 1
    
    cap.release()
    
    print("-" * 80)
    print()
    print(f"=== SUMMARY ===")
    print(f"Total sampled frames: {frame_count // frame_interval}")
    print(f"Frames with matched face: {len(results)}")
    print(f"Annotated frames saved to: {output_dir}/")
    print()
    
    if results:
        # Emotion distribution
        from collections import Counter
        emotions = [r['emotion'] for r in results]
        emotion_counts = Counter(emotions)
        
        print("Emotion distribution:")
        for emo, count in emotion_counts.most_common():
            pct = count / len(results) * 100
            print(f"  {emo}: {count} frames ({pct:.1f}%)")
        
        print()
        print("Frame-by-frame details saved. Check the images in the output folder!")
        print("Look for:")
        print("  - Blue boxes = all detected faces")
        print("  - Green boxes = matched main character")
        print("  - Emotion probabilities on each frame")


if __name__ == "__main__":
    import sys
    
    video_path = sys.argv[1] if len(sys.argv) > 1 else "videos/test_vid.mp4"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "data/diagnosis"
    
    diagnose_video(video_path, output_dir)

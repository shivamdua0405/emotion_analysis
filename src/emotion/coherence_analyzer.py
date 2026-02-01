"""
Coherence/Accuracy analyzer for multi-face emotion analysis.
Measures how well emotions agree across multiple people in the same scene.

Academic basis:
- Emotional Synchrony: People in shared social contexts often experience similar emotions
- Inter-person Agreement: If multiple people at a birthday show "happy", model is working correctly
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Emotion similarity matrix - how "close" are two emotions?
# 1.0 = same, 0.0 = opposite
EMOTION_SIMILARITY = {
    ('happy', 'happy'): 1.0,
    ('happy', 'surprise'): 0.7,  # Often co-occur (pleasant surprise)
    ('happy', 'neutral'): 0.5,
    ('happy', 'sad'): 0.1,
    ('happy', 'angry'): 0.1,
    ('happy', 'fear'): 0.2,
    ('happy', 'disgust'): 0.1,
    
    ('sad', 'sad'): 1.0,
    ('sad', 'fear'): 0.6,
    ('sad', 'neutral'): 0.4,
    ('sad', 'angry'): 0.4,  # Can co-occur (frustration)
    ('sad', 'disgust'): 0.3,
    ('sad', 'surprise'): 0.3,
    
    ('angry', 'angry'): 1.0,
    ('angry', 'disgust'): 0.6,  # Often co-occur
    ('angry', 'fear'): 0.3,
    ('angry', 'neutral'): 0.3,
    ('angry', 'surprise'): 0.4,
    
    ('fear', 'fear'): 1.0,
    ('fear', 'surprise'): 0.7,  # Often co-occur (startled)
    ('fear', 'neutral'): 0.3,
    ('fear', 'disgust'): 0.4,
    
    ('surprise', 'surprise'): 1.0,
    ('surprise', 'neutral'): 0.4,
    ('surprise', 'disgust'): 0.3,
    
    ('disgust', 'disgust'): 1.0,
    ('disgust', 'neutral'): 0.3,
    
    ('neutral', 'neutral'): 1.0,
}


def get_emotion_similarity(emotion1: str, emotion2: str) -> float:
    """
    Get similarity score between two emotions.
    
    Args:
        emotion1: First emotion
        emotion2: Second emotion
        
    Returns:
        Similarity score 0.0-1.0
    """
    e1, e2 = emotion1.lower(), emotion2.lower()
    
    # Check both orderings
    if (e1, e2) in EMOTION_SIMILARITY:
        return EMOTION_SIMILARITY[(e1, e2)]
    if (e2, e1) in EMOTION_SIMILARITY:
        return EMOTION_SIMILARITY[(e2, e1)]
    
    # Default for unknown pairs
    return 0.3


class CoherenceAnalyzer:
    """Analyzes emotion coherence/agreement across multiple tracked faces."""
    
    def __init__(self):
        logger.info("CoherenceAnalyzer initialized")
    
    def analyze_coherence(self, multi_face_results: Dict[str, List[Dict]]) -> Dict:
        """
        Analyze emotion coherence across multiple faces.
        
        Args:
            multi_face_results: Dictionary mapping face_id to list of emotion detections
                               Each detection: {'timestamp', 'emotion', 'confidence'}
                               
        Returns:
            Dictionary containing coherence metrics:
            - exact_agreement_rate: % of frames where all faces show exact same emotion
            - similarity_score: Average emotion similarity across all face pairs
            - pairwise_agreement: Agreement rates for each pair of faces
            - temporal_coherence: How well emotions align over time
            - overall_coherence_score: Combined metric (0-100%)
        """
        face_ids = list(multi_face_results.keys())
        
        if len(face_ids) < 2:
            logger.warning("Need at least 2 faces for coherence analysis")
            return {
                'exact_agreement_rate': 1.0,
                'similarity_score': 1.0,
                'pairwise_agreement': {},
                'temporal_coherence': [],
                'overall_coherence_score': 100.0,
                'interpretation': "Only one face selected - coherence analysis requires multiple faces."
            }
        
        # Build timestamp-aligned emotion data
        aligned_data = self._align_timestamps(multi_face_results)
        
        if not aligned_data:
            return {
                'exact_agreement_rate': 0.0,
                'similarity_score': 0.0,
                'pairwise_agreement': {},
                'temporal_coherence': [],
                'overall_coherence_score': 0.0,
                'interpretation': "No overlapping timestamps found between faces."
            }
        
        # Calculate metrics
        exact_agreement_rate = self._calculate_exact_agreement(aligned_data)
        similarity_score = self._calculate_similarity_score(aligned_data)
        pairwise_agreement = self._calculate_pairwise_agreement(aligned_data, face_ids)
        temporal_coherence = self._calculate_temporal_coherence(aligned_data)
        
        # Combined score (weighted average)
        overall_score = (
            exact_agreement_rate * 0.4 +
            similarity_score * 0.4 +
            (sum(pairwise_agreement.values()) / len(pairwise_agreement) if pairwise_agreement else 0) * 0.2
        ) * 100
        
        # Generate interpretation
        interpretation = self._generate_interpretation(overall_score, exact_agreement_rate, similarity_score)
        
        return {
            'exact_agreement_rate': exact_agreement_rate,
            'similarity_score': similarity_score,
            'pairwise_agreement': pairwise_agreement,
            'temporal_coherence': temporal_coherence,
            'overall_coherence_score': overall_score,
            'aligned_timestamps_count': len(aligned_data),
            'interpretation': interpretation
        }
    
    def _align_timestamps(self, multi_face_results: Dict[str, List[Dict]], 
                         tolerance: float = 0.5) -> List[Dict]:
        """
        Align emotion data by timestamp across all faces.
        
        Args:
            multi_face_results: Results for each face
            tolerance: Timestamp matching tolerance in seconds
            
        Returns:
            List of aligned data points, each containing emotions for all faces
        """
        face_ids = list(multi_face_results.keys())
        
        # Get all unique timestamps from first face as reference
        reference_face = face_ids[0]
        reference_timestamps = [d['timestamp'] for d in multi_face_results[reference_face]]
        
        aligned_data = []
        
        for ref_ts in reference_timestamps:
            aligned_point = {'timestamp': ref_ts, 'emotions': {}}
            all_faces_found = True
            
            for face_id in face_ids:
                # Find closest timestamp within tolerance
                face_data = multi_face_results[face_id]
                best_match = None
                best_diff = float('inf')
                
                for d in face_data:
                    diff = abs(d['timestamp'] - ref_ts)
                    if diff < best_diff and diff <= tolerance:
                        best_diff = diff
                        best_match = d
                
                if best_match:
                    aligned_point['emotions'][face_id] = best_match['emotion']
                else:
                    all_faces_found = False
                    break
            
            if all_faces_found:
                aligned_data.append(aligned_point)
        
        logger.info(f"Aligned {len(aligned_data)} timestamps across {len(face_ids)} faces")
        return aligned_data
    
    def _calculate_exact_agreement(self, aligned_data: List[Dict]) -> float:
        """Calculate percentage of timestamps where all faces show exact same emotion."""
        if not aligned_data:
            return 0.0
        
        exact_matches = 0
        
        for point in aligned_data:
            emotions = list(point['emotions'].values())
            if len(set(emotions)) == 1:  # All same
                exact_matches += 1
        
        return exact_matches / len(aligned_data)
    
    def _calculate_similarity_score(self, aligned_data: List[Dict]) -> float:
        """Calculate average emotion similarity across all timestamps."""
        if not aligned_data:
            return 0.0
        
        total_similarity = 0.0
        total_pairs = 0
        
        for point in aligned_data:
            emotions = list(point['emotions'].values())
            
            # Calculate pairwise similarity
            for i in range(len(emotions)):
                for j in range(i + 1, len(emotions)):
                    similarity = get_emotion_similarity(emotions[i], emotions[j])
                    total_similarity += similarity
                    total_pairs += 1
        
        return total_similarity / total_pairs if total_pairs > 0 else 0.0
    
    def _calculate_pairwise_agreement(self, aligned_data: List[Dict], 
                                      face_ids: List[str]) -> Dict[str, float]:
        """Calculate agreement rate for each pair of faces."""
        pairwise = {}
        
        for i in range(len(face_ids)):
            for j in range(i + 1, len(face_ids)):
                face1, face2 = face_ids[i], face_ids[j]
                pair_key = f"{face1}_vs_{face2}"
                
                matches = 0
                total = 0
                
                for point in aligned_data:
                    if face1 in point['emotions'] and face2 in point['emotions']:
                        if point['emotions'][face1] == point['emotions'][face2]:
                            matches += 1
                        total += 1
                
                pairwise[pair_key] = matches / total if total > 0 else 0.0
        
        return pairwise
    
    def _calculate_temporal_coherence(self, aligned_data: List[Dict]) -> List[Dict]:
        """Calculate coherence at each timestamp for visualization."""
        temporal = []
        
        for point in aligned_data:
            emotions = list(point['emotions'].values())
            
            # Calculate average pairwise similarity at this timestamp
            if len(emotions) >= 2:
                similarities = []
                for i in range(len(emotions)):
                    for j in range(i + 1, len(emotions)):
                        similarities.append(get_emotion_similarity(emotions[i], emotions[j]))
                
                avg_similarity = sum(similarities) / len(similarities)
            else:
                avg_similarity = 1.0
            
            temporal.append({
                'timestamp': point['timestamp'],
                'coherence': avg_similarity,
                'emotions': point['emotions'],
                'exact_match': len(set(emotions)) == 1
            })
        
        return temporal
    
    def _generate_interpretation(self, overall_score: float, 
                                 exact_agreement: float, 
                                 similarity: float) -> str:
        """Generate human-readable interpretation of coherence results."""
        if overall_score >= 80:
            quality = "Excellent"
            explanation = ("The emotions detected across different people are highly consistent. "
                          "This strongly suggests the model is accurately detecting emotions, "
                          "as people in the same social context typically share similar emotional states.")
        elif overall_score >= 60:
            quality = "Good"
            explanation = ("The emotions show good agreement across people. "
                          "While not perfectly aligned, similar emotional patterns suggest "
                          "the model is capturing genuine emotional cues.")
        elif overall_score >= 40:
            quality = "Moderate"
            explanation = ("There is moderate agreement in emotions across people. "
                          "Some variation is expected as individuals may react differently to the same context. "
                          "The model appears to be detecting individual emotional responses.")
        elif overall_score >= 20:
            quality = "Low"
            explanation = ("Low agreement between detected emotions. "
                          "This could indicate: (1) Different people reacting differently, "
                          "(2) Model struggling with certain face angles, or "
                          "(3) Varied lighting affecting detection.")
        else:
            quality = "Very Low"
            explanation = ("Very low agreement suggests either the people have genuinely different "
                          "emotional states, or there may be detection challenges.")
        
        return f"**{quality} Coherence ({overall_score:.1f}%)**\n\n{explanation}\n\n" \
               f"- Exact emotion match rate: {exact_agreement*100:.1f}%\n" \
               f"- Emotion similarity score: {similarity*100:.1f}%"
    
    def generate_coherence_report(self, coherence_results: Dict) -> str:
        """Generate a detailed text report of coherence analysis."""
        lines = [
            "=" * 60,
            "MULTI-FACE EMOTION COHERENCE REPORT",
            "=" * 60,
            "",
            f"Overall Coherence Score: {coherence_results['overall_coherence_score']:.1f}%",
            f"Exact Agreement Rate: {coherence_results['exact_agreement_rate']*100:.1f}%",
            f"Emotion Similarity Score: {coherence_results['similarity_score']*100:.1f}%",
            f"Aligned Timestamps: {coherence_results.get('aligned_timestamps_count', 'N/A')}",
            "",
            "Pairwise Agreement:",
        ]
        
        for pair, rate in coherence_results.get('pairwise_agreement', {}).items():
            lines.append(f"  {pair}: {rate*100:.1f}%")
        
        lines.extend([
            "",
            "Interpretation:",
            coherence_results['interpretation'],
            "",
            "=" * 60
        ])
        
        return "\n".join(lines)

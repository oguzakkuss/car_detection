"""Fuse depth information with object detections"""

import numpy as np
from typing import Optional, Dict
from dataclasses import dataclass
from collections import deque
import logging

logger = logging.getLogger(__name__)


@dataclass
class FusedObject:
    """Object with fused depth information"""
    track_id: int
    bbox: tuple  # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float
    distance: Optional[float]  # meters
    age: int
    velocity: Optional[float] = None  # m/s (negative = approaching)


class DepthFusion:
    """Fuses depth maps with tracked objects"""
    
    def __init__(self, config: dict):
        """
        Initialize depth fusion
        
        Args:
            config: Fusion configuration dictionary
        """
        self.roi_fraction = config['roi_fraction']
        self.median_filter_size = config['median_filter_size']
        self.ema_alpha = config['ema_alpha']
        self.min_valid_pixels = config['min_valid_pixels']
        
        # Track history for each object
        self.distance_history: Dict[int, deque] = {}  # track_id -> deque of (timestamp, distance)
        
        logger.info(f"DepthFusion initialized - ROI fraction: {self.roi_fraction}")
    
    def extract_distance(self, depth_map: np.ndarray, bbox: tuple) -> Optional[float]:
        """
        Extract distance from depth map for a bounding box.
        We focus on the lower, central part of the box and bias toward the
        closest surface to reduce background influence.
        """
        x1, y1, x2, y2 = bbox
        h, w = depth_map.shape

        # Clamp bbox to image bounds
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            return None

        # Use lower portion of bbox (closer to ground/front of vehicle)
        roi_height = int((y2 - y1) * self.roi_fraction)
        roi_y1 = max(0, y2 - roi_height)

        # Focus on central 50% of the box horizontally
        box_width = x2 - x1
        if box_width <= 0:
            return None
        cx = (x1 + x2) / 2.0
        half_w = box_width * 0.25  # central 50%
        rx1 = int(max(0, cx - half_w))
        rx2 = int(min(w, cx + half_w))
        if rx2 <= rx1:
            rx1, rx2 = x1, x2

        # Extract ROI
        roi = depth_map[roi_y1:y2, rx1:rx2]

        # Get valid depths
        valid_depths = roi[roi > 0]

        if valid_depths.size < self.min_valid_pixels:
            return None

        # Use a lower percentile (30th) to bias toward the nearest surface
        distance = float(np.percentile(valid_depths, 30))

        return distance
    
    def update_distance_history(self, track_id: int, timestamp: float, distance: Optional[float]):
        """
        Update distance history for a track
        
        Args:
            track_id: Track ID
            timestamp: Current timestamp
            distance: Measured distance
        """
        if distance is None:
            return
        
        if track_id not in self.distance_history:
            self.distance_history[track_id] = deque(maxlen=self.median_filter_size)
        
        self.distance_history[track_id].append((timestamp, distance))
    
    def get_smoothed_distance(self, track_id: int) -> Optional[float]:
        """
        Get smoothed distance using EMA
        
        Args:
            track_id: Track ID
            
        Returns:
            Smoothed distance or None
        """
        if track_id not in self.distance_history or len(self.distance_history[track_id]) == 0:
            return None
        
        # Get recent distances
        distances = [d for _, d in self.distance_history[track_id]]
        
        if len(distances) == 0:
            return None
        
        # Apply EMA
        smoothed = distances[0]
        for d in distances[1:]:
            smoothed = self.ema_alpha * d + (1 - self.ema_alpha) * smoothed
        
        return smoothed
    
    def estimate_velocity(self, track_id: int) -> Optional[float]:
        """
        Estimate velocity from distance history
        
        Args:
            track_id: Track ID
            
        Returns:
            Velocity in m/s (negative = approaching) or None
        """
        if track_id not in self.distance_history or len(self.distance_history[track_id]) < 2:
            return None
        
        history = list(self.distance_history[track_id])
        
        # Need at least 2 points
        if len(history) < 2:
            return None
        
        # Use first and last points
        t1, d1 = history[0]
        t2, d2 = history[-1]
        
        dt = t2 - t1
        
        if dt < 0.1:  # Need at least 0.1s
            return None
        
        # Velocity = (d2 - d1) / dt
        # Negative velocity means approaching
        velocity = (d2 - d1) / dt
        
        return velocity
    
    def fuse(self, tracked_objects: list, depth_map: np.ndarray, timestamp: float) -> list:
        """
        Fuse tracked objects with depth information
        
        Args:
            tracked_objects: List of TrackedObject
            depth_map: Depth map in meters
            timestamp: Current timestamp
            
        Returns:
            List of FusedObject
        """
        fused_objects = []

        for obj in tracked_objects:
            # Extract instantaneous distance; do not use velocity for now
            distance = self.extract_distance(depth_map, obj.bbox)

            fused_objects.append(FusedObject(
                track_id=obj.track_id,
                bbox=obj.bbox,
                class_id=obj.class_id,
                class_name=obj.class_name,
                confidence=obj.confidence,
                distance=distance,
                age=obj.age,
                velocity=None,
            ))
        
        # Clean up old tracks
        active_ids = {obj.track_id for obj in tracked_objects}
        stale_ids = [tid for tid in self.distance_history.keys() if tid not in active_ids]
        for tid in stale_ids:
            del self.distance_history[tid]
        
        return fused_objects
    
    def reset(self):
        """Reset fusion state"""
        self.distance_history.clear()


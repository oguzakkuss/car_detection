"""SORT (Simple Online and Realtime Tracking) implementation"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from filterpy.kalman import KalmanFilter
import logging

logger = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    """Tracked object with ID and history"""
    track_id: int
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float
    age: int  # Number of frames tracked
    hits: int  # Number of detection hits
    time_since_update: int  # Frames since last update


class KalmanBoxTracker:
    """Kalman filter for bounding box tracking"""
    
    count = 0
    
    def __init__(self, bbox: np.ndarray):
        """
        Initialize Kalman filter for bbox tracking
        
        Args:
            bbox: Initial bounding box [x1, y1, x2, y2]
        """
        # State: [x_center, y_center, area, aspect_ratio, dx, dy, da, dar]
        self.kf = KalmanFilter(dim_x=8, dim_z=4)
        
        # State transition matrix
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1]
        ])
        
        # Measurement matrix
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0]
        ])
        
        # Measurement noise
        self.kf.R *= 10.0
        
        # Process noise
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        
        # State covariance
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        
        # Initialize state
        self.kf.x[:4] = self._bbox_to_z(bbox)
        
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
    
    def _bbox_to_z(self, bbox: np.ndarray) -> np.ndarray:
        """Convert bbox [x1,y1,x2,y2] to [x_center, y_center, area, aspect_ratio]"""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.0
        y = bbox[1] + h / 2.0
        s = w * h  # area
        r = w / float(h + 1e-6)  # aspect ratio
        return np.array([x, y, s, r]).reshape((4, 1))
    
    def _z_to_bbox(self, z: np.ndarray) -> np.ndarray:
        """Convert [x_center, y_center, area, aspect_ratio] to bbox [x1,y1,x2,y2]"""
        w = np.sqrt(z[2] * z[3])
        h = z[2] / (w + 1e-6)
        x1 = z[0] - w / 2.0
        y1 = z[1] - h / 2.0
        x2 = z[0] + w / 2.0
        y2 = z[1] + h / 2.0
        return np.array([x1, y1, x2, y2]).reshape((1, 4))
    
    def update(self, bbox: np.ndarray):
        """Update state with new detection"""
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._bbox_to_z(bbox))
    
    def predict(self) -> np.ndarray:
        """Predict next state and return predicted bbox"""
        if self.kf.x[2] + self.kf.x[6] <= 0:
            self.kf.x[6] = 0
        
        self.kf.predict()
        self.age += 1
        
        if self.time_since_update > 0:
            self.hit_streak = 0
        
        self.time_since_update += 1
        self.history.append(self._z_to_bbox(self.kf.x[:4]))
        
        return self.history[-1]
    
    def get_state(self) -> np.ndarray:
        """Return current bbox estimate"""
        return self._z_to_bbox(self.kf.x[:4])


def iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
    """
    Calculate IoU between two bboxes
    
    Args:
        bbox1: [x1, y1, x2, y2]
        bbox2: [x1, y1, x2, y2]
        
    Returns:
        IoU value
    """
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    
    union = area1 + area2 - intersection
    
    if union == 0:
        return 0.0
    
    return intersection / union


def associate_detections_to_trackers(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float = 0.3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Associate detections to tracked objects using IoU
    
    Args:
        detections: Nx4 array of detections [x1,y1,x2,y2]
        trackers: Mx4 array of tracked boxes
        iou_threshold: IoU threshold for matching
        
    Returns:
        (matches, unmatched_detections, unmatched_trackers)
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0,), dtype=int)
    
    if len(detections) == 0:
        return np.empty((0, 2), dtype=int), np.empty((0,), dtype=int), np.arange(len(trackers))
    
    # Compute IoU matrix
    iou_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers):
            iou_matrix[d, t] = iou(det, trk)
    
    # Greedy matching
    matched_indices = []
    
    if min(iou_matrix.shape) > 0:
        # Find best matches
        for _ in range(min(len(detections), len(trackers))):
            # Find maximum IoU
            max_iou = iou_matrix.max()
            
            if max_iou < iou_threshold:
                break
            
            # Get indices
            d, t = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            matched_indices.append([d, t])
            
            # Zero out matched row and column
            iou_matrix[d, :] = 0
            iou_matrix[:, t] = 0
    
    matched_indices = np.array(matched_indices) if len(matched_indices) > 0 else np.empty((0, 2), dtype=int)
    
    unmatched_detections = []
    for d in range(len(detections)):
        if len(matched_indices) == 0 or d not in matched_indices[:, 0]:
            unmatched_detections.append(d)
    
    unmatched_trackers = []
    for t in range(len(trackers)):
        if len(matched_indices) == 0 or t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)
    
    return matched_indices, np.array(unmatched_detections), np.array(unmatched_trackers)


class SORTTracker:
    """SORT tracker for multiple objects"""
    
    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        """
        Initialize SORT tracker
        
        Args:
            max_age: Maximum frames to keep track without detection
            min_hits: Minimum hits before track is confirmed
            iou_threshold: IoU threshold for matching
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        
        # Store additional info per tracker
        self.tracker_info = {}  # track_id -> (class_id, class_name, confidence)
    
    def update(self, detections: List[Tuple[Tuple[int, int, int, int], int, str, float]]) -> List[TrackedObject]:
        """
        Update tracker with new detections
        
        Args:
            detections: List of (bbox, class_id, class_name, confidence)
            
        Returns:
            List of tracked objects
        """
        self.frame_count += 1
        
        # Get predicted locations from existing trackers
        trks = np.zeros((len(self.trackers), 4))
        to_delete = []
        
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            trks[t, :] = pos
            if np.any(np.isnan(pos)):
                to_delete.append(t)
        
        # Remove invalid trackers
        for t in reversed(to_delete):
            self.trackers.pop(t)
        
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        
        # Convert detections to array
        if len(detections) > 0:
            dets = np.array([det[0] for det in detections])
        else:
            dets = np.empty((0, 4))
        
        # Associate detections to trackers
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, self.iou_threshold
        )
        
        # Update matched trackers
        for m in matched:
            self.trackers[m[1]].update(dets[m[0]])
            # Update tracker info
            _, class_id, class_name, conf = detections[m[0]]
            self.tracker_info[self.trackers[m[1]].id] = (class_id, class_name, conf)
        
        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            bbox, class_id, class_name, conf = detections[i]
            trk = KalmanBoxTracker(np.array(bbox))
            self.trackers.append(trk)
            self.tracker_info[trk.id] = (class_id, class_name, conf)
        
        # Return tracked objects
        tracked_objects = []
        for trk in reversed(self.trackers):
            if trk.id not in self.tracker_info:
                continue
            
            d = trk.get_state()[0]
            
            # Only return confirmed tracks
            if trk.time_since_update < 1 and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                class_id, class_name, conf = self.tracker_info[trk.id]
                tracked_objects.append(TrackedObject(
                    track_id=trk.id,
                    bbox=(int(d[0]), int(d[1]), int(d[2]), int(d[3])),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=conf,
                    age=trk.age,
                    hits=trk.hits,
                    time_since_update=trk.time_since_update
                ))
            
            # Remove dead tracks
            if trk.time_since_update > self.max_age:
                self.trackers.remove(trk)
                if trk.id in self.tracker_info:
                    del self.tracker_info[trk.id]
        
        return tracked_objects
    
    def reset(self):
        """Reset tracker"""
        self.trackers = []
        self.tracker_info = {}
        self.frame_count = 0
        KalmanBoxTracker.count = 0


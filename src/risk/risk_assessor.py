"""Risk assessment and warning logic"""

import time
from enum import Enum
from typing import Dict, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Risk level enumeration"""
    SAFE = "safe"
    NEAR = "near"
    CLOSE = "close"
    CRITICAL = "critical"


@dataclass
class RiskAssessment:
    """Risk assessment result"""
    track_id: int
    class_name: str
    distance: Optional[float]
    velocity: Optional[float]  # kept for logging compatibility, but not used
    ttc: Optional[float]       # kept for logging compatibility, but not used
    risk_level: RiskLevel
    should_warn: bool
    bbox: tuple


class RiskAssessor:
    """Assess collision risk and determine when to warn"""
    
    def __init__(self, config: dict):
        """
        Initialize risk assessor
        
        Args:
            config: Risk configuration dictionary
        """
        # Thresholds (distance-based only)
        self.near_threshold = config['thresholds']['near_m']
        self.close_threshold = config['thresholds']['close_m']
        self.critical_threshold = config['thresholds']['critical_m']
        
        # Hysteresis
        self.hysteresis_factor = config['hysteresis']['lower_factor']
        
        # Rate limiting
        self.min_interval = config['rate_limiting']['min_interval_s']
        self.global_min_interval = config['rate_limiting']['global_min_interval_s']
        
        # State tracking
        self.last_warning_time: Dict[int, float] = {}  # track_id -> timestamp
        self.last_global_warning_time: float = 0
        self.current_risk_level: Dict[int, RiskLevel] = {}  # track_id -> RiskLevel
        
        logger.info(f"RiskAssessor initialized - Critical: {self.critical_threshold}m, Close: {self.close_threshold}m, Near: {self.near_threshold}m")
    
    def determine_risk_level(
        self, 
        distance: Optional[float],
        current_level: Optional[RiskLevel] = None
    ) -> RiskLevel:
        """
        Determine risk level based on distance, velocity, and TTC
        
        Args:
            distance: Distance in meters
            velocity: Velocity in m/s (negative = approaching)
            current_level: Current risk level for hysteresis
            
        Returns:
            Risk level
        """
        if distance is None:
            return RiskLevel.SAFE
        
        # Determine base risk level from distance only
        if distance <= self.critical_threshold:
            base_level = RiskLevel.CRITICAL
        elif distance <= self.close_threshold:
            base_level = RiskLevel.CLOSE
        elif distance <= self.near_threshold:
            base_level = RiskLevel.NEAR
        else:
            base_level = RiskLevel.SAFE
        
        # Apply hysteresis
        if current_level is not None:
            # If escalating, use base level
            if self._risk_level_value(base_level) > self._risk_level_value(current_level):
                return base_level
            
            # If de-escalating, apply hysteresis
            if base_level == RiskLevel.SAFE and current_level != RiskLevel.SAFE:
                # Need to be further away to de-escalate
                threshold = self._get_threshold(current_level) * self.hysteresis_factor
                if distance < threshold:
                    return current_level
            
            return base_level
        
        return base_level
    
    def _risk_level_value(self, level: RiskLevel) -> int:
        """Get numeric value for risk level comparison"""
        return {
            RiskLevel.SAFE: 0,
            RiskLevel.NEAR: 1,
            RiskLevel.CLOSE: 2,
            RiskLevel.CRITICAL: 3
        }[level]
    
    def _get_threshold(self, level: RiskLevel) -> float:
        """Get distance threshold for risk level"""
        return {
            RiskLevel.NEAR: self.near_threshold,
            RiskLevel.CLOSE: self.close_threshold,
            RiskLevel.CRITICAL: self.critical_threshold,
            RiskLevel.SAFE: float('inf')
        }[level]
    
    def should_warn(self, track_id: int, risk_level: RiskLevel, current_time: float) -> bool:
        """
        Determine if warning should be issued
        
        Args:
            track_id: Track ID
            risk_level: Current risk level
            current_time: Current timestamp
            
        Returns:
            True if should warn
        """
        # No warning for safe level
        if risk_level == RiskLevel.SAFE:
            return False
        
        # Check global rate limit
        if current_time - self.last_global_warning_time < self.global_min_interval:
            return False
        
        # Check per-object rate limit
        if track_id in self.last_warning_time:
            elapsed = current_time - self.last_warning_time[track_id]
            if elapsed < self.min_interval:
                return False
        
        return True
    
    def update_warning_time(self, track_id: int, current_time: float):
        """Update last warning time for track"""
        self.last_warning_time[track_id] = current_time
        self.last_global_warning_time = current_time
    
    def assess(self, fused_objects: list, current_time: float) -> list:
        """
        Assess risk for all objects
        
        Args:
            fused_objects: List of FusedObject
            current_time: Current timestamp
            
        Returns:
            List of RiskAssessment
        """
        assessments = []
        
        for obj in fused_objects:
            # Get current risk level for hysteresis
            current_level = self.current_risk_level.get(obj.track_id, None)
            
            # Determine risk level using distance only
            risk_level = self.determine_risk_level(obj.distance, current_level)
            
            # Update current level
            self.current_risk_level[obj.track_id] = risk_level
            
            # Determine if should warn
            should_warn_flag = self.should_warn(obj.track_id, risk_level, current_time)
            
            # If warning issued, update time
            if should_warn_flag:
                self.update_warning_time(obj.track_id, current_time)
            
            assessments.append(RiskAssessment(
                track_id=obj.track_id,
                class_name=obj.class_name,
                distance=obj.distance,
                velocity=None,
                ttc=None,
                risk_level=risk_level,
                should_warn=should_warn_flag,
                bbox=obj.bbox
            ))
        
        # Clean up old tracks
        active_ids = {obj.track_id for obj in fused_objects}
        stale_ids = [tid for tid in self.current_risk_level.keys() if tid not in active_ids]
        for tid in stale_ids:
            del self.current_risk_level[tid]
            if tid in self.last_warning_time:
                del self.last_warning_time[tid]
        
        return assessments
    
    def reset(self):
        """Reset assessor state"""
        self.last_warning_time.clear()
        self.current_risk_level.clear()
        self.last_global_warning_time = 0


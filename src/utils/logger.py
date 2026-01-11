"""Event and telemetry logging"""

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class EventLogger:
    """Logs events and telemetry to CSV and JSON"""
    
    def __init__(self, config: dict):
        """
        Initialize event logger
        
        Args:
            config: Logging configuration dictionary
        """
        self.enabled = config['enabled']
        self.log_dir = Path(config['log_dir'])
        self.log_detections = config['log_detections']
        self.log_warnings = config['log_warnings']
        self.log_fps = config['log_fps']
        
        # Create log directory
        if self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create timestamped log files
        self.session_id = time.strftime("%Y%m%d_%H%M%S")
        self.events_file = None
        self.telemetry_file = None
        self.csv_writer = None
        
        if self.enabled:
            self._initialize_files(config)
        
        # Telemetry buffer
        self.telemetry_buffer = []
        
        logger.info(f"EventLogger initialized - Session: {self.session_id}")
    
    def _initialize_files(self, config: dict):
        """Initialize log files"""
        # Events CSV
        events_filename = self.log_dir / f"events_{self.session_id}.csv"
        self.events_file = open(events_filename, 'w', newline='')
        self.csv_writer = csv.writer(self.events_file)
        
        # Write header
        self.csv_writer.writerow([
            'timestamp', 'event_type', 'track_id', 'class_name',
            'distance_m', 'velocity_ms', 'ttc_s', 'risk_level',
            'confidence', 'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2'
        ])
        
        # Telemetry JSON
        telemetry_filename = self.log_dir / f"telemetry_{self.session_id}.json"
        self.telemetry_file = telemetry_filename
        
        logger.info(f"Events log: {events_filename}")
        logger.info(f"Telemetry log: {telemetry_filename}")
    
    def log_detection(
        self,
        timestamp: float,
        track_id: int,
        class_name: str,
        confidence: float,
        bbox: tuple,
        distance: Optional[float] = None,
        velocity: Optional[float] = None
    ):
        """Log a detection event"""
        if not self.enabled or not self.log_detections:
            return
        
        self.csv_writer.writerow([
            timestamp, 'detection', track_id, class_name,
            distance if distance is not None else '',
            velocity if velocity is not None else '',
            '', '',  # ttc, risk_level
            confidence,
            bbox[0], bbox[1], bbox[2], bbox[3]
        ])
    
    def log_warning(
        self,
        timestamp: float,
        track_id: int,
        class_name: str,
        risk_level: str,
        distance: Optional[float] = None,
        velocity: Optional[float] = None,
        ttc: Optional[float] = None,
        bbox: tuple = (0, 0, 0, 0)
    ):
        """Log a warning event"""
        if not self.enabled or not self.log_warnings:
            return
        
        self.csv_writer.writerow([
            timestamp, 'warning', track_id, class_name,
            distance if distance is not None else '',
            velocity if velocity is not None else '',
            ttc if ttc is not None else '',
            risk_level,
            '',  # confidence
            bbox[0], bbox[1], bbox[2], bbox[3]
        ])
        
        # Flush to ensure warning is written immediately
        self.events_file.flush()
    
    def log_frame_telemetry(
        self,
        timestamp: float,
        fps: float,
        num_detections: int,
        num_warnings: int,
        processing_time_ms: float
    ):
        """Log frame telemetry"""
        if not self.enabled or not self.log_fps:
            return
        
        self.telemetry_buffer.append({
            'timestamp': timestamp,
            'fps': fps,
            'num_detections': num_detections,
            'num_warnings': num_warnings,
            'processing_time_ms': processing_time_ms
        })
    
    def save_telemetry(self):
        """Save telemetry buffer to JSON"""
        if not self.enabled or not self.telemetry_buffer:
            return
        
        with open(self.telemetry_file, 'w') as f:
            json.dump(self.telemetry_buffer, f, indent=2)
        
        logger.info(f"Saved {len(self.telemetry_buffer)} telemetry records")
    
    def close(self):
        """Close log files"""
        if self.enabled:
            if self.events_file:
                self.events_file.close()
            
            self.save_telemetry()
            
            logger.info("EventLogger closed")


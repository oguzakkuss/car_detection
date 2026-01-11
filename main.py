#!/usr/bin/env python3
"""Main pipeline for stereo vision obstacle detection system"""

import sys
import time
import yaml
import logging
import argparse
from pathlib import Path
import numpy as np

from src.stereo import StereoCalibrator, DepthEstimator
from src.detection import YOLODetector
from src.tracking import SORTTracker
from src.fusion import DepthFusion
from src.risk import RiskAssessor, RiskLevel
from src.audio import AudioEngine
from src.ui import Visualizer
from src.utils import EventLogger, StereoCamera
from src.utils.camera import VideoStereoCamera


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('system.log')
        ]
    )


def load_config(config_path: str) -> dict:
    """Load configuration from YAML"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class ObstacleDetectionPipeline:
    """Main pipeline integrating all modules"""
    
    def __init__(self, config: dict):
        """
        Initialize pipeline
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize modules
        self.logger.info("Initializing modules...")
        
        # Stereo calibration
        self.calibrator = StereoCalibrator(
            pattern_size=tuple(config['calibration']['checkerboard']['pattern_size']),
            square_size_mm=config['calibration']['checkerboard']['square_size_mm']
        )
        
        # Load calibration
        calib_file = config['stereo']['calibration_file']
        if Path(calib_file).exists():
            self.calibrator.load(calib_file)
            self.logger.info("Calibration loaded successfully")
        else:
            self.logger.error(f"Calibration file not found: {calib_file}")
            self.logger.error("Please run calibration tool first: python calibrate.py")
            raise FileNotFoundError(f"Calibration file not found: {calib_file}")
        
        # Depth estimator
        self.depth_estimator = DepthEstimator(
            config['stereo'],
            self.calibrator.get_focal_length(),
            self.calibrator.get_baseline_mm()
        )
        
        # Object detector
        self.detector = YOLODetector(config['detection'])
        
        # Tracker
        if config['tracking']['enabled']:
            self.tracker = SORTTracker(
                max_age=config['tracking']['max_age'],
                min_hits=config['tracking']['min_hits'],
                iou_threshold=config['tracking']['iou_threshold']
            )
        else:
            self.tracker = None
        
        # Fusion
        self.fusion = DepthFusion(config['fusion'])
        
        # Risk assessor
        self.risk_assessor = RiskAssessor(config['risk'])
        
        # Audio engine
        self.audio_engine = AudioEngine(config['audio'])
        
        # Visualizer
        self.visualizer = Visualizer(config['ui'])
        
        # Event logger
        self.event_logger = EventLogger(config['logging'])
        
        # Camera
        if config['replay']['enabled']:
            self.camera = VideoStereoCamera(
                config['replay']['video_left'],
                config['replay']['video_right'],
                config['replay']['playback_speed']
            )
        else:
            threaded_capture = config['performance'].get('thread_optimization', False)
            self.camera = StereoCamera(config['cameras'], threaded=threaded_capture)
        
        # Performance tracking
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()
        
        self.logger.info("Pipeline initialized successfully")
    
    def process_frame(self, left_frame: np.ndarray, right_frame: np.ndarray, timestamp: float):
        """
        Process a single stereo frame pair
        
        Args:
            left_frame: Left camera frame
            right_frame: Right camera frame
            timestamp: Frame timestamp
            
        Returns:
            Processing results
        """
        frame_start = time.time()
        
        # 1. Rectify stereo pair
        left_rect, right_rect = self.calibrator.rectify(left_frame, right_frame)
        
        # 2. Compute depth
        depth_map, disparity = self.depth_estimator.compute_depth(left_rect, right_rect)
        
        # 3. Detect objects
        detections = self.detector.detect(left_rect)
        
        # 4. Track objects
        if self.tracker is not None:
            # Convert detections to tracker format
            tracker_input = [(det.bbox, det.class_id, det.class_name, det.confidence) for det in detections]
            tracked_objects = self.tracker.update(tracker_input)
        else:
            # Create pseudo-tracked objects from detections
            from src.tracking import TrackedObject
            tracked_objects = [
                TrackedObject(
                    track_id=i,
                    bbox=det.bbox,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    age=1,
                    hits=1,
                    time_since_update=0
                )
                for i, det in enumerate(detections)
            ]
        
        # 5. Fuse depth with detections
        fused_objects = self.fusion.fuse(tracked_objects, depth_map, timestamp)
        
        # 6. Assess risk
        assessments = self.risk_assessor.assess(fused_objects, timestamp)
        
        # 7. Issue warnings
        for assessment in assessments:
            if assessment.should_warn:
                self.audio_engine.play_warning(assessment.risk_level.value)
                
                # Log warning
                self.event_logger.log_warning(
                    timestamp,
                    assessment.track_id,
                    assessment.class_name,
                    assessment.risk_level.value,
                    assessment.distance,
                    assessment.velocity,
                    assessment.ttc,
                    assessment.bbox
                )
                
                self.logger.warning(
                    f"WARNING: {assessment.class_name} (ID {assessment.track_id}) - "
                    f"{assessment.risk_level.value.upper()} - Distance: {assessment.distance:.1f}m"
                )
        
        # 8. Log detections
        for fused in fused_objects:
            self.event_logger.log_detection(
                timestamp,
                fused.track_id,
                fused.class_name,
                fused.confidence,
                fused.bbox,
                fused.distance,
                fused.velocity
            )
        
        # 9. Update FPS
        frame_time = time.time() - frame_start
        self.frame_count += 1
        elapsed = time.time() - self.start_time
        self.fps = self.frame_count / elapsed if elapsed > 0 else 0
        
        # 10. Log telemetry
        num_warnings = sum(1 for a in assessments if a.should_warn)
        self.event_logger.log_frame_telemetry(
            timestamp,
            self.fps,
            len(fused_objects),
            num_warnings,
            frame_time * 1000
        )
        
        return {
            'left_rect': left_rect,
            'right_rect': right_rect,
            'depth_map': depth_map,
            'assessments': assessments,
            'fps': self.fps,
            'processing_time_ms': frame_time * 1000
        }
    
    def run(self):
        """Run main pipeline loop"""
        self.logger.info("Starting pipeline...")
        
        # Open camera
        if not self.camera.open():
            self.logger.error("Failed to open camera")
            return
        
        try:
            self.start_time = time.time()
            
            while True:
                # Read frame
                ret, left_frame, right_frame = self.camera.read()
                
                if not ret:
                    self.logger.info("End of video or camera disconnected")
                    break
                
                timestamp = time.time()
                
                # Process frame
                results = self.process_frame(left_frame, right_frame, timestamp)
                
                # Visualize
                depth_vis = self.depth_estimator.visualize_depth(results['depth_map'])
                status = f"Objects: {len(results['assessments'])} | Latency: {results['processing_time_ms']:.1f}ms"
                
                self.visualizer.show(
                    results['left_rect'],
                    results['right_rect'],
                    depth_vis,
                    results['assessments'],
                    results['fps'],
                    status
                )
                
                # Handle key presses
                key = self.visualizer.wait_key(1)
                
                if key == ord('q'):
                    self.logger.info("Quit requested")
                    break
                elif key == ord('a'):
                    # Toggle audio
                    enabled = self.audio_engine.toggle_enabled()
                    self.logger.info(f"Audio {'enabled' if enabled else 'disabled'}")
                elif key == ord('r'):
                    # Reset trackers
                    if self.tracker:
                        self.tracker.reset()
                    self.fusion.reset()
                    self.risk_assessor.reset()
                    self.logger.info("Trackers reset")
                
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        
        except Exception as e:
            self.logger.error(f"Pipeline error: {e}", exc_info=True)
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources"""
        self.logger.info("Cleaning up...")
        
        self.camera.release()
        self.visualizer.close()
        self.audio_engine.stop()
        self.event_logger.close()
        
        # Print statistics
        elapsed = time.time() - self.start_time
        self.logger.info(f"Session statistics:")
        self.logger.info(f"  Frames processed: {self.frame_count}")
        self.logger.info(f"  Duration: {elapsed:.1f}s")
        self.logger.info(f"  Average FPS: {self.fps:.1f}")
        
        self.logger.info("Shutdown complete")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Stereo Vision Obstacle Detection System')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("Stereo Vision Obstacle Detection System")
    logger.info("=" * 80)
    
    # Load configuration
    try:
        config = load_config(args.config)
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return 1
    
    # Create and run pipeline
    try:
        pipeline = ObstacleDetectionPipeline(config)
        pipeline.run()
    except Exception as e:
        logger.error(f"Failed to initialize or run pipeline: {e}", exc_info=True)
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())


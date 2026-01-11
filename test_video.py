#!/usr/bin/env python3
"""Test the system with a single video file (mono mode)"""

import sys
import cv2
import yaml
import logging
import argparse
from pathlib import Path

# Add src to path
sys.path.append('src')

from detection import YOLODetector
from tracking import SORTTracker
from ui import Visualizer
from utils import EventLogger

def setup_logging():
    """Setup logging"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def main():
    """Main function for video testing"""
    parser = argparse.ArgumentParser(description='Test stereo vision system with video')
    parser.add_argument('video_path', help='Path to video file')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--output', help='Output video path (optional)')
    
    args = parser.parse_args()
    
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # Load config
    config = load_config()
    
    # Initialize components (mono mode - no stereo/depth)
    logger.info("Initializing components...")
    
    detector = YOLODetector(config['detection'])
    
    if config['tracking']['enabled']:
        tracker = SORTTracker(
            max_age=config['tracking']['max_age'],
            min_hits=config['tracking']['min_hits'],
            iou_threshold=config['tracking']['iou_threshold']
        )
    else:
        tracker = None
    
    visualizer = Visualizer(config['ui'])
    event_logger = EventLogger(config['logging'])
    
    # Open video
    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video: {args.video_path}")
        return 1
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"Video: {width}x{height}, {fps:.1f} FPS, {total_frames} frames")
    
    # Setup output video if requested
    out_writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        logger.info(f"Output video: {args.output}")
    
    frame_count = 0
    start_time = cv2.getTickCount()
    
    logger.info("Starting video processing...")
    logger.info("Press 'q' to quit, 'space' to pause")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.info("End of video")
                break
            
            frame_count += 1
            
            # Detect objects
            detections = detector.detect(frame)
            
            # Track objects
            if tracker is not None:
                tracker_input = [(det.bbox, det.class_id, det.class_name, det.confidence) for det in detections]
                tracked_objects = tracker.update(tracker_input)
            else:
                # Create pseudo-tracked objects
                from tracking import TrackedObject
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
            
            # Create mock assessments for visualization
            assessments = []
            for obj in tracked_objects:
                from risk import RiskAssessment, RiskLevel
                assessments.append(RiskAssessment(
                    track_id=obj.track_id,
                    class_name=obj.class_name,
                    distance=None,  # No depth in mono mode
                    velocity=None,
                    ttc=None,
                    risk_level=RiskLevel.SAFE,  # No risk assessment in mono mode
                    should_warn=False,
                    bbox=obj.bbox
                ))
            
            # Log detections
            timestamp = frame_count / fps
            for obj in tracked_objects:
                event_logger.log_detection(
                    timestamp,
                    obj.track_id,
                    obj.class_name,
                    obj.confidence,
                    obj.bbox
                )
            
            # Calculate FPS
            current_time = cv2.getTickCount()
            elapsed = (current_time - start_time) / cv2.getTickFrequency()
            current_fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Visualize
            status = f"Frame: {frame_count}/{total_frames} | Objects: {len(assessments)} | FPS: {current_fps:.1f}"
            visualizer.show(
                frame,
                assessments=assessments,
                fps=current_fps,
                status=status
            )
            
            # Write to output video
            if out_writer:
                out_writer.write(frame)
            
            # Handle keys
            key = visualizer.wait_key(1)
            if key == ord('q'):
                logger.info("Quit requested")
                break
            elif key == ord(' '):  # Space to pause
                logger.info("Paused. Press any key to continue...")
                cv2.waitKey(0)
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        if out_writer:
            out_writer.release()
        visualizer.close()
        event_logger.close()
        
        # Print statistics
        elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
        logger.info(f"Processed {frame_count} frames in {elapsed:.1f}s")
        logger.info(f"Average FPS: {frame_count/elapsed:.1f}")
        logger.info("Test complete!")
    
    return 0

if __name__ == '__main__':
    sys.exit(main())

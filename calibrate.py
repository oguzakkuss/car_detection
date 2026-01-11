#!/usr/bin/env python3
"""Stereo camera calibration tool"""

import sys
import time
import yaml
import logging
import argparse
import cv2
from pathlib import Path

from src.stereo import StereoCalibrator
from src.utils import StereoCamera


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def load_config(config_path: str) -> dict:
    """Load configuration from YAML"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class CalibrationTool:
    """Interactive calibration tool"""
    
    def __init__(self, config: dict):
        """
        Initialize calibration tool
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize calibrator
        calib_config = config['calibration']['checkerboard']
        self.calibrator = StereoCalibrator(
            pattern_size=tuple(calib_config['pattern_size']),
            square_size_mm=calib_config['square_size_mm']
        )
        
        # Camera
        self.camera = StereoCamera(config['cameras'])
        
        # Capture settings
        self.num_images = config['calibration']['capture']['num_images']
        self.min_interval = config['calibration']['capture']['min_capture_interval_s']
        self.max_reproj_error = config['calibration']['validation']['max_reprojection_error']
        
        # State
        self.num_captured = 0
        self.last_capture_time = 0
        
        self.logger.info("CalibrationTool initialized")
        self.logger.info(f"Pattern: {calib_config['pattern_size']} corners, {calib_config['square_size_mm']}mm squares")
        self.logger.info(f"Target: {self.num_images} image pairs")
    
    def draw_corners(self, image, corners, found: bool):
        """Draw checkerboard corners on image"""
        if found:
            cv2.drawChessboardCorners(image, self.calibrator.pattern_size, corners, found)
        return image

    def _detect_corners(self, gray_image):
        """Wrapper that reuses calibrator's detection pipeline"""
        # The calibrator helper already tries multiple strategies
        return self.calibrator._detect_corners(gray_image)
    
    def run(self):
        """Run calibration capture loop"""
        self.logger.info("Starting calibration...")
        self.logger.info("Position the checkerboard pattern in various poses")
        self.logger.info("Press SPACE to capture, Q to quit, C to calibrate")
        
        # Open camera
        if not self.camera.open():
            self.logger.error("Failed to open cameras")
            return False
        
        try:
            while True:
                # Read frames
                ret, left_frame, right_frame = self.camera.read()
                
                if not ret:
                    self.logger.error("Failed to read from cameras")
                    break
                
                # Display frames
                left_display = left_frame.copy()
                right_display = right_frame.copy()
                
                # Find corners
                gray_left = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
                gray_right = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
                
                ret_left, corners_left = self._detect_corners(gray_left)
                ret_right, corners_right = self._detect_corners(gray_right)
                
                # Draw corners
                left_display = self.draw_corners(left_display, corners_left, ret_left)
                right_display = self.draw_corners(right_display, corners_right, ret_right)
                
                # Status
                status_color = (0, 255, 0) if (ret_left and ret_right) else (0, 0, 255)
                status_text = f"Captured: {self.num_captured}/{self.num_images}"
                
                cv2.putText(left_display, status_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)
                
                if ret_left and ret_right:
                    cv2.putText(left_display, "Pattern found - Press SPACE", (10, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(left_display, "Pattern not found", (10, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Show
                combined = cv2.hconcat([left_display, right_display])
                cv2.imshow('Stereo Calibration', combined)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    self.logger.info("Quit requested")
                    break
                
                elif key == ord(' '):
                    # Capture
                    current_time = time.time()
                    
                    if current_time - self.last_capture_time < self.min_interval:
                        self.logger.warning(f"Too soon, wait {self.min_interval}s between captures")
                        continue
                    
                    if ret_left and ret_right:
                        if self.calibrator.find_corners(left_frame, right_frame):
                            self.num_captured += 1
                            self.last_capture_time = current_time
                            self.logger.info(f"Captured {self.num_captured}/{self.num_images}")
                            
                            if self.num_captured >= self.num_images:
                                self.logger.info("Enough images captured!")
                                self.logger.info("Press C to calibrate or Q to quit")
                        else:
                            self.logger.warning("Failed to add image pair")
                    else:
                        self.logger.warning("Pattern not found in both images")
                
                elif key == ord('c'):
                    # Calibrate
                    if self.num_captured < 10:
                        self.logger.warning(f"Need at least 10 images, have {self.num_captured}")
                        continue
                    
                    self.logger.info("Starting calibration computation...")
                    
                    try:
                        rms_error, reproj_error = self.calibrator.calibrate()
                        
                        self.logger.info(f"Calibration complete!")
                        self.logger.info(f"RMS error: {rms_error:.4f}")
                        self.logger.info(f"Reprojection error: {reproj_error:.4f} pixels")
                        
                        if reproj_error > self.max_reproj_error:
                            self.logger.warning(f"Reprojection error exceeds threshold ({self.max_reproj_error})")
                            self.logger.warning("Consider recalibrating with better images")
                        
                        # Save
                        calib_file = self.config['stereo']['calibration_file']
                        self.calibrator.save(calib_file)
                        
                        self.logger.info("Calibration saved successfully!")
                        
                        # Show rectification
                        self.show_rectification(left_frame, right_frame)
                        
                        break
                    
                    except Exception as e:
                        self.logger.error(f"Calibration failed: {e}", exc_info=True)
        
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        
        finally:
            self.camera.release()
            cv2.destroyAllWindows()
        
        return True
    
    def show_rectification(self, left_frame, right_frame):
        """Show rectified images with horizontal lines"""
        self.logger.info("Showing rectification result...")
        self.logger.info("Press any key to close")
        
        # Rectify
        left_rect, right_rect = self.calibrator.rectify(left_frame, right_frame)
        
        # Draw horizontal lines
        h, w = left_rect.shape[:2]
        combined = cv2.hconcat([left_rect, right_rect])
        
        for i in range(10):
            y = int((i + 1) * h / 11)
            cv2.line(combined, (0, y), (w * 2, y), (0, 255, 0), 1)
        
        cv2.imshow('Rectified Stereo Pair', combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Stereo Camera Calibration Tool')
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
    logger.info("Stereo Camera Calibration Tool")
    logger.info("=" * 80)
    
    # Load configuration
    try:
        config = load_config(args.config)
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return 1
    
    # Run calibration
    try:
        tool = CalibrationTool(config)
        if tool.run():
            logger.info("Calibration complete!")
            return 0
        else:
            logger.error("Calibration failed")
            return 1
    except Exception as e:
        logger.error(f"Calibration error: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())


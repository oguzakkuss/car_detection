"""Stereo camera interface"""

import cv2
import numpy as np
from typing import Tuple, Optional
import logging
import threading
import time

logger = logging.getLogger(__name__)


class StereoCamera:
    """Interface for stereo camera pair"""
    
    def __init__(self, config: dict, threaded: bool = False):
        """
        Initialize stereo camera
        
        Args:
            config: Camera configuration dictionary
            threaded: Whether to use threading for capture
        """
        self.left_index = config['camera_indices'][0]
        self.right_index = config['camera_indices'][1]
        self.width = config['resolution']['width']
        self.height = config['resolution']['height']
        self.fps = config['fps']
        self.threaded = threaded
        
        self.left_cap = None
        self.right_cap = None
        
        # Threading state
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.current_frames = (False, None, None)
        
        logger.info(f"StereoCamera initialized - Left: {self.left_index}, Right: {self.right_index}, Threaded: {self.threaded}")
    
    def open(self) -> bool:
        """
        Open camera streams
        
        Returns:
            True if successful
        """
        # Open left camera
        self.left_cap = cv2.VideoCapture(self.left_index)
        if not self.left_cap.isOpened():
            logger.error(f"Failed to open left camera (index {self.left_index})")
            return False
        
        # Open right camera
        self.right_cap = cv2.VideoCapture(self.right_index)
        if not self.right_cap.isOpened():
            logger.error(f"Failed to open right camera (index {self.right_index})")
            self.left_cap.release()
            return False
        
        # Set properties
        for cap in [self.left_cap, self.right_cap]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            # Disable auto buffer if possible to reduce latency
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        logger.info("Stereo cameras opened successfully")
        
        if self.threaded:
            self.start()
            
        return True
    
    def start(self):
        """Start capture thread"""
        if self.running:
            return
            
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        logger.info("Camera capture thread started")
        
        # Wait for first frame to avoid immediate exit in main loop
        start_wait = time.time()
        while time.time() - start_wait < 5.0:  # 5 second timeout
            with self.lock:
                if self.current_frames[0]:
                    break
            time.sleep(0.1)
        else:
            logger.warning("Timed out waiting for first frame from thread")

    def _update(self):
        """Thread implementation for continuous capture"""
        while self.running:
            if self.left_cap is None or self.right_cap is None:
                time.sleep(0.01)
                continue
                
            # Grab both frames (sync attempt)
            self.left_cap.grab()
            self.right_cap.grab()
            
            # Retrieve frames
            ret_left, left_frame = self.left_cap.retrieve()
            ret_right, right_frame = self.right_cap.retrieve()
            
            if ret_left and ret_right:
                with self.lock:
                    self.current_frames = (True, left_frame, right_frame)
            else:
                logger.warning("Failed to retrieve frames in thread")
                # Don't update current_frames if failed
                
            # Sleep slightly to prevent CPU spinning if cameras are slow? 
            # Actually, grab() blocks until frame available usually, so no sleep needed.
    
    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Read stereo frame pair
        
        Returns:
            (success, left_image, right_image)
        """
        if self.threaded:
            with self.lock:
                return self.current_frames
                
        if self.left_cap is None or self.right_cap is None:
            return False, None, None
        
        # Synchronized grab and retrieve for non-threaded mode too
        self.left_cap.grab()
        self.right_cap.grab()
        
        ret_left, left_frame = self.left_cap.retrieve()
        ret_right, right_frame = self.right_cap.retrieve()
        
        if not ret_left or not ret_right:
            logger.warning("Failed to read from cameras")
            return False, None, None
        
        return True, left_frame, right_frame
    
    def release(self):
        """Release camera resources"""
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
            
        if self.left_cap is not None:
            self.left_cap.release()
        if self.right_cap is not None:
            self.right_cap.release()
        
        logger.info("Stereo cameras released")
    
    def is_opened(self) -> bool:
        """Check if cameras are opened"""
        return (self.left_cap is not None and self.left_cap.isOpened() and
                self.right_cap is not None and self.right_cap.isOpened())


class VideoStereoCamera:
    """Stereo camera from video files (for replay)"""
    
    def __init__(self, left_video: str, right_video: str, playback_speed: float = 1.0):
        """
        Initialize video stereo camera
        
        Args:
            left_video: Path to left video file
            right_video: Path to right video file
            playback_speed: Playback speed multiplier
        """
        self.left_video = left_video
        self.right_video = right_video
        self.playback_speed = playback_speed
        
        self.left_cap = None
        self.right_cap = None
        
        logger.info(f"VideoStereoCamera initialized - Speed: {playback_speed}x")
    
    def open(self) -> bool:
        """Open video files"""
        self.left_cap = cv2.VideoCapture(self.left_video)
        if not self.left_cap.isOpened():
            logger.error(f"Failed to open left video: {self.left_video}")
            return False
        
        self.right_cap = cv2.VideoCapture(self.right_video)
        if not self.right_cap.isOpened():
            logger.error(f"Failed to open right video: {self.right_video}")
            self.left_cap.release()
            return False
        
        logger.info("Video files opened successfully")
        return True
    
    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """Read frame pair from videos"""
        if self.left_cap is None or self.right_cap is None:
            return False, None, None
        
        ret_left, left_frame = self.left_cap.read()
        ret_right, right_frame = self.right_cap.read()
        
        if not ret_left or not ret_right:
            # End of video
            return False, None, None
        
        return True, left_frame, right_frame
    
    def release(self):
        """Release video resources"""
        if self.left_cap is not None:
            self.left_cap.release()
        if self.right_cap is not None:
            self.right_cap.release()
        
        logger.info("Video files released")
    
    def is_opened(self) -> bool:
        """Check if videos are opened"""
        return (self.left_cap is not None and self.left_cap.isOpened() and
                self.right_cap is not None and self.right_cap.isOpened())


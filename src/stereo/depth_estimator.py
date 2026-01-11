"""Depth estimation using stereo vision"""

import cv2
import numpy as np
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class DepthEstimator:
    """Estimates depth from rectified stereo pairs using SGBM"""
    
    def __init__(self, config: dict, focal_length: float, baseline_mm: float):
        """
        Initialize depth estimator
        
        Args:
            config: Stereo configuration dictionary
            focal_length: Focal length from calibration (pixels)
            baseline_mm: Baseline between cameras (millimeters)
        """
        self.focal_length = focal_length
        self.baseline_mm = baseline_mm
        self.min_depth_m = config['depth_range']['min_m']
        self.max_depth_m = config['depth_range']['max_m']
        self.far_threshold_m = config['depth_range']['far_threshold_m']
        
        # Create SGBM matcher
        disp_config = config['disparity']
        
        self.min_disparity = disp_config['min_disparity']
        self.num_disparities = disp_config['num_disparities']
        self.block_size = disp_config['block_size']
        
        if config['disparity']['mode'] == 'sgbm':
            self.left_matcher = cv2.StereoSGBM_create(
                minDisparity=self.min_disparity,
                numDisparities=self.num_disparities,
                blockSize=self.block_size,
                P1=8 * 3 * self.block_size ** 2,
                P2=32 * 3 * self.block_size ** 2,
                disp12MaxDiff=disp_config['disp12_max_diff'],
                uniquenessRatio=disp_config['uniqueness_ratio'],
                speckleWindowSize=disp_config['speckle_window_size'],
                speckleRange=disp_config['speckle_range'],
                preFilterCap=disp_config['pre_filter_cap'],
                mode=cv2.STEREO_SGBM_MODE_SGBM
            )
        else:
            self.left_matcher = cv2.StereoSGBM_create(
                minDisparity=self.min_disparity,
                numDisparities=self.num_disparities,
                blockSize=self.block_size,
                P1=8 * 3 * self.block_size ** 2,
                P2=32 * 3 * self.block_size ** 2,
                disp12MaxDiff=disp_config['disp12_max_diff'],
                uniquenessRatio=disp_config['uniqueness_ratio'],
                speckleWindowSize=disp_config['speckle_window_size'],
                speckleRange=disp_config['speckle_range'],
                preFilterCap=disp_config['pre_filter_cap'],
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
            )
        
        # WLS filter for post-processing
        self.use_wls = config['wls_filter']['enabled']
        if self.use_wls:
            self.right_matcher = cv2.ximgproc.createRightMatcher(self.left_matcher)
            self.wls_filter = cv2.ximgproc.createDisparityWLSFilter(self.left_matcher)
            self.wls_filter.setLambda(config['wls_filter']['lambda'])
            self.wls_filter.setSigmaColor(config['wls_filter']['sigma'])
        
        # Processing resolution
        self.processing_width = config['processing_resolution']['width']
        self.processing_height = config['processing_resolution']['height']
        
        logger.info(f"DepthEstimator initialized - Focal: {focal_length:.2f}px, Baseline: {baseline_mm:.2f}mm")
        logger.info(f"Disparity range: {self.min_disparity} to {self.min_disparity + self.num_disparities}")
    
    def compute_disparity(self, left_rect: np.ndarray, right_rect: np.ndarray) -> np.ndarray:
        """
        Compute disparity map from rectified stereo pair
        
        Args:
            left_rect: Rectified left image
            right_rect: Rectified right image
            
        Returns:
            Disparity map (float32, in pixels)
        """
        # Resize for processing if needed
        original_size = (left_rect.shape[1], left_rect.shape[0])
        if (self.processing_width, self.processing_height) != original_size:
            left_proc = cv2.resize(left_rect, (self.processing_width, self.processing_height))
            right_proc = cv2.resize(right_rect, (self.processing_width, self.processing_height))
        else:
            left_proc = left_rect
            right_proc = right_rect
        
        # Convert to grayscale if needed
        if len(left_proc.shape) == 3:
            left_gray = cv2.cvtColor(left_proc, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_proc, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_proc
            right_gray = right_proc
        
        # Compute disparity
        if self.use_wls:
            # Compute both left and right disparities for WLS filtering
            disparity_left = self.left_matcher.compute(left_gray, right_gray)
            disparity_right = self.right_matcher.compute(right_gray, left_gray)
            
            # Apply WLS filter
            disparity = self.wls_filter.filter(disparity_left, left_gray, None, disparity_right)
        else:
            disparity = self.left_matcher.compute(left_gray, right_gray)
        
        # Convert to float and scale
        disparity = disparity.astype(np.float32) / 16.0
        
        # Resize back if needed
        if (self.processing_width, self.processing_height) != original_size:
            disparity = cv2.resize(disparity, original_size)
            # Scale disparity values accordingly
            scale_x = original_size[0] / self.processing_width
            disparity *= scale_x
        
        return disparity
    
    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        """
        Convert disparity map to depth map
        
        Args:
            disparity: Disparity map in pixels
            
        Returns:
            Depth map in meters
        """
        # Avoid division by zero
        depth = np.zeros_like(disparity, dtype=np.float32)
        valid_mask = disparity > 0
        
        # z = f * B / disparity
        # Convert baseline from mm to m
        depth[valid_mask] = (self.focal_length * self.baseline_mm / 1000.0) / disparity[valid_mask]
        
        # Clamp to valid range
        depth[depth < self.min_depth_m] = 0
        depth[depth > self.max_depth_m] = 0
        
        return depth
    
    def compute_depth(self, left_rect: np.ndarray, right_rect: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute depth map from rectified stereo pair
        
        Args:
            left_rect: Rectified left image
            right_rect: Rectified right image
            
        Returns:
            (depth_map, disparity_map) tuple
        """
        disparity = self.compute_disparity(left_rect, right_rect)
        depth = self.disparity_to_depth(disparity)
        
        return depth, disparity
    
    def get_depth_at_point(self, depth_map: np.ndarray, x: int, y: int, radius: int = 5) -> Optional[float]:
        """
        Get depth at a specific point with local averaging
        
        Args:
            depth_map: Depth map
            x: X coordinate
            y: Y coordinate
            radius: Radius for local averaging
            
        Returns:
            Depth in meters or None if invalid
        """
        h, w = depth_map.shape
        
        # Clamp coordinates
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        
        # Extract local region
        y1 = max(0, y - radius)
        y2 = min(h, y + radius + 1)
        x1 = max(0, x - radius)
        x2 = min(w, x + radius + 1)
        
        region = depth_map[y1:y2, x1:x2]
        valid_depths = region[region > 0]
        
        if len(valid_depths) > 0:
            return np.median(valid_depths)
        
        return None
    
    def get_depth_in_roi(self, depth_map: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Optional[float]:
        """
        Get median depth in a ROI
        
        Args:
            depth_map: Depth map
            x1, y1, x2, y2: ROI coordinates
            
        Returns:
            Median depth in meters or None if invalid
        """
        h, w = depth_map.shape
        
        # Clamp coordinates
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h))
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        roi = depth_map[y1:y2, x1:x2]
        valid_depths = roi[roi > 0]
        
        if len(valid_depths) > 0:
            return np.median(valid_depths)
        
        return None
    
    def visualize_depth(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Create a visualization of the depth map
        
        Args:
            depth_map: Depth map in meters
            
        Returns:
            Color-coded depth visualization (BGR)
        """
        # Normalize to 0-255 range
        depth_vis = depth_map.copy()
        depth_vis[depth_vis > self.max_depth_m] = 0
        depth_vis[depth_vis > 0] = np.clip(depth_vis[depth_vis > 0], 0, self.far_threshold_m)
        
        if depth_vis.max() > 0:
            depth_vis = (depth_vis / self.far_threshold_m * 255).astype(np.uint8)
        else:
            depth_vis = np.zeros_like(depth_vis, dtype=np.uint8)
        
        # Apply colormap
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        
        # Set invalid regions to black
        depth_color[depth_map == 0] = [0, 0, 0]
        
        return depth_color


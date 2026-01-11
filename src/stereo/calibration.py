"""Stereo camera calibration module"""

import cv2
import numpy as np
import os
import logging
from pathlib import Path
from typing import Tuple, Optional, List

logger = logging.getLogger(__name__)


class StereoCalibrator:
    """Handles stereo camera calibration using checkerboard pattern"""
    
    def __init__(self, pattern_size: Tuple[int, int], square_size_mm: float):
        """
        Initialize stereo calibrator
        
        Args:
            pattern_size: (cols, rows) of internal corners in checkerboard
            square_size_mm: Size of each square in millimeters
        """
        self.pattern_size = pattern_size
        self.square_size_mm = square_size_mm
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        # Prepare object points
        self.objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
        self.objp *= square_size_mm
        
        # Storage for calibration data
        self.objpoints = []  # 3D points in real world
        self.imgpoints_left = []  # 2D points in left image
        self.imgpoints_right = []  # 2D points in right image
        self.image_size = None
        
        # Calibration results
        self.camera_matrix_left = None
        self.dist_coeffs_left = None
        self.camera_matrix_right = None
        self.dist_coeffs_right = None
        self.R = None  # Rotation matrix
        self.T = None  # Translation vector
        self.E = None  # Essential matrix
        self.F = None  # Fundamental matrix
        self.R1 = None  # Rectification transform for left camera
        self.R2 = None  # Rectification transform for right camera
        self.P1 = None  # Projection matrix for left camera
        self.P2 = None  # Projection matrix for right camera
        self.Q = None  # Disparity-to-depth mapping matrix
        self.roi_left = None
        self.roi_right = None
        
        # Rectification maps
        self.map1_left = None
        self.map2_left = None
        self.map1_right = None
        self.map2_right = None
    
    def find_corners(self, img_left: np.ndarray, img_right: np.ndarray) -> bool:
        """
        Find checkerboard corners in stereo pair
        
        Args:
            img_left: Left camera image
            img_right: Right camera image
            
        Returns:
            True if corners found in both images
        """
        gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY) if len(img_left.shape) == 3 else img_left
        gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY) if len(img_right.shape) == 3 else img_right
        
        # Find corners
        ret_left, corners_left = self._detect_corners(gray_left)
        ret_right, corners_right = self._detect_corners(gray_right)
        
        if ret_left and ret_right:
            # Refine corners
            corners_left = cv2.cornerSubPix(gray_left, corners_left, (11, 11), (-1, -1), self.criteria)
            corners_right = cv2.cornerSubPix(gray_right, corners_right, (11, 11), (-1, -1), self.criteria)
            
            # Store
            self.objpoints.append(self.objp)
            self.imgpoints_left.append(corners_left)
            self.imgpoints_right.append(corners_right)
            
            if self.image_size is None:
                self.image_size = gray_left.shape[::-1]
            
            return True
        
        return False

    def _detect_corners(self, gray: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Detect checkerboard corners with multiple strategies while keeping
        to APIs that are stable on macOS (avoid findChessboardCornersSB which
        triggers segfaults on some OpenCV builds).
        """
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

        def try_find(image: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
            try:
                return cv2.findChessboardCorners(image, self.pattern_size, flags)
            except cv2.error:
                return False, None

        # Attempt 1: raw grayscale
        ret, corners = try_find(gray)
        if ret:
            return ret, corners

        # Attempt 2: histogram equalization (improves contrast)
        equalized = cv2.equalizeHist(gray)
        ret, corners = try_find(equalized)
        if ret:
            return ret, corners

        # Attempt 3: slight Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        ret, corners = try_find(blurred)
        if ret:
            return ret, corners

        # Attempt 4: shrink the image (helps when corners are large)
        resized = cv2.resize(gray, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
        ret, corners = try_find(resized)
        if ret and corners is not None:
            # Scale corners back to original resolution
            corners = corners / 0.75
            return True, corners

        return False, None
    
    def calibrate(self) -> Tuple[float, float]:
        """
        Perform stereo calibration
        
        Returns:
            (rms_error, reprojection_error) tuple
        """
        if len(self.objpoints) < 10:
            raise ValueError(f"Need at least 10 image pairs, got {len(self.objpoints)}")
        
        logger.info(f"Calibrating with {len(self.objpoints)} image pairs...")
        
        # Calibrate individual cameras first (keep per-view poses)
        ret_left, self.camera_matrix_left, self.dist_coeffs_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
            self.objpoints, self.imgpoints_left, self.image_size, None, None
        )
        
        ret_right, self.camera_matrix_right, self.dist_coeffs_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
            self.objpoints, self.imgpoints_right, self.image_size, None, None
        )
        
        logger.info(f"Individual calibration - Left RMS: {ret_left:.4f}, Right RMS: {ret_right:.4f}")
        
        # Stereo calibration
        flags = cv2.CALIB_FIX_INTRINSIC
        
        ret, self.camera_matrix_left, self.dist_coeffs_left, \
        self.camera_matrix_right, self.dist_coeffs_right, \
        self.R, self.T, self.E, self.F = cv2.stereoCalibrate(
            self.objpoints,
            self.imgpoints_left,
            self.imgpoints_right,
            self.camera_matrix_left,
            self.dist_coeffs_left,
            self.camera_matrix_right,
            self.dist_coeffs_right,
            self.image_size,
            criteria=self.criteria,
            flags=flags
        )
        
        logger.info(f"Stereo calibration RMS error: {ret:.4f}")
        logger.info(f"Baseline: {np.linalg.norm(self.T):.2f} mm")
        
        # Stereo rectification
        # CALIB_ZERO_DISPARITY ensures principal points are aligned and epipolar lines are horizontal
        self.R1, self.R2, self.P1, self.P2, self.Q, self.roi_left, self.roi_right = \
            cv2.stereoRectify(
                self.camera_matrix_left,
                self.dist_coeffs_left,
                self.camera_matrix_right,
                self.dist_coeffs_right,
                self.image_size,
                self.R,
                self.T,
                flags=cv2.CALIB_ZERO_DISPARITY,
                alpha=0
            )
        
        # Compute rectification maps
        self.map1_left, self.map2_left = cv2.initUndistortRectifyMap(
            self.camera_matrix_left, self.dist_coeffs_left, self.R1, self.P1,
            self.image_size, cv2.CV_16SC2
        )
        
        self.map1_right, self.map2_right = cv2.initUndistortRectifyMap(
            self.camera_matrix_right, self.dist_coeffs_right, self.R2, self.P2,
            self.image_size, cv2.CV_16SC2
        )
        
        # Calculate reprojection error using per-view poses
        reproj_error = self._calculate_reprojection_error(
            rvecs_left, tvecs_left, rvecs_right, tvecs_right
        )
        logger.info(f"Mean reprojection error: {reproj_error:.4f} pixels")
        
        return ret, reproj_error
    
    def _calculate_reprojection_error(
        self,
        rvecs_left: List[np.ndarray],
        tvecs_left: List[np.ndarray],
        rvecs_right: List[np.ndarray],
        tvecs_right: List[np.ndarray],
    ) -> float:
        """Calculate mean reprojection error across all views for both cameras."""
        total_err = 0.0
        total_pts = 0
        
        num_views = len(self.objpoints)
        for i in range(num_views):
            # Left camera
            proj_left, _ = cv2.projectPoints(
                self.objpoints[i], rvecs_left[i], tvecs_left[i],
                self.camera_matrix_left, self.dist_coeffs_left
            )
            err_left = cv2.norm(self.imgpoints_left[i], proj_left, cv2.NORM_L2)
            
            # Right camera
            proj_right, _ = cv2.projectPoints(
                self.objpoints[i], rvecs_right[i], tvecs_right[i],
                self.camera_matrix_right, self.dist_coeffs_right
            )
            err_right = cv2.norm(self.imgpoints_right[i], proj_right, cv2.NORM_L2)
            
            n_left = len(self.imgpoints_left[i])
            n_right = len(self.imgpoints_right[i])
            
            total_err += (err_left + err_right)
            total_pts += (n_left + n_right)
        
        # Mean reprojection error per point (pixels)
        return float(total_err) / float(total_pts) if total_pts > 0 else float('inf')
    
    def save(self, filepath: str):
        """Save calibration data"""
        if self.camera_matrix_left is None:
            raise ValueError("No calibration data to save")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        np.savez(
            filepath,
            camera_matrix_left=self.camera_matrix_left,
            dist_coeffs_left=self.dist_coeffs_left,
            camera_matrix_right=self.camera_matrix_right,
            dist_coeffs_right=self.dist_coeffs_right,
            R=self.R,
            T=self.T,
            E=self.E,
            F=self.F,
            R1=self.R1,
            R2=self.R2,
            P1=self.P1,
            P2=self.P2,
            Q=self.Q,
            roi_left=self.roi_left,
            roi_right=self.roi_right,
            map1_left=self.map1_left,
            map2_left=self.map2_left,
            map1_right=self.map1_right,
            map2_right=self.map2_right,
            image_size=self.image_size
        )
        
        logger.info(f"Calibration saved to {filepath}")
    
    def load(self, filepath: str):
        """Load calibration data"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Calibration file not found: {filepath}")
        
        data = np.load(filepath)
        
        self.camera_matrix_left = data['camera_matrix_left']
        self.dist_coeffs_left = data['dist_coeffs_left']
        self.camera_matrix_right = data['camera_matrix_right']
        self.dist_coeffs_right = data['dist_coeffs_right']
        self.R = data['R']
        self.T = data['T']
        self.E = data['E']
        self.F = data['F']
        self.R1 = data['R1']
        self.R2 = data['R2']
        self.P1 = data['P1']
        self.P2 = data['P2']
        self.Q = data['Q']
        self.roi_left = tuple(data['roi_left'])
        self.roi_right = tuple(data['roi_right'])
        self.map1_left = data['map1_left']
        self.map2_left = data['map2_left']
        self.map1_right = data['map1_right']
        self.map2_right = data['map2_right']
        self.image_size = tuple(data['image_size'])
        
        baseline_mm = np.linalg.norm(self.T)
        logger.info(f"Calibration loaded from {filepath}")
        logger.info(f"Baseline: {baseline_mm:.2f} mm")
    
    def rectify(self, img_left: np.ndarray, img_right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Rectify stereo pair
        
        Args:
            img_left: Left camera image
            img_right: Right camera image
            
        Returns:
            (rectified_left, rectified_right) tuple
        """
        if self.map1_left is None:
            raise ValueError("Calibration data not loaded")
        
        rect_left = cv2.remap(img_left, self.map1_left, self.map2_left, cv2.INTER_LINEAR)
        rect_right = cv2.remap(img_right, self.map1_right, self.map2_right, cv2.INTER_LINEAR)
        
        return rect_left, rect_right
    
    def get_baseline_mm(self) -> float:
        """Get baseline in millimeters"""
        if self.T is None:
            raise ValueError("Calibration data not loaded")
        return np.linalg.norm(self.T)
    
    def get_focal_length(self) -> float:
        """Get focal length from projection matrix"""
        if self.P1 is None:
            raise ValueError("Calibration data not loaded")
        return self.P1[0, 0]


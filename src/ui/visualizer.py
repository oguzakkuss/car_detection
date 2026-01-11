"""Visualization and UI overlay"""

import cv2
import numpy as np
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class Visualizer:
    """Handles visualization and UI overlay"""
    
    def __init__(self, config: dict):
        """
        Initialize visualizer
        
        Args:
            config: UI configuration dictionary
        """
        self.enabled = config['enabled']
        self.window_name = config['window_name']
        self.display_mode = config['display_mode']
        self.show_fps = config['show_fps']
        self.show_distance = config['show_distance']
        self.show_confidence = config['show_confidence']
        self.show_track_id = config['show_track_id']
        
        self.box_thickness = config['overlay']['box_thickness']
        self.font_scale = config['overlay']['font_scale']
        self.font_thickness = config['overlay']['font_thickness']
        
        self.colors = {
            'safe': tuple(config['colors']['safe']),
            'near': tuple(config['colors']['near']),
            'close': tuple(config['colors']['close']),
            'critical': tuple(config['colors']['critical'])
        }
        
        if self.enabled:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        
        logger.info(f"Visualizer initialized - Mode: {self.display_mode}")
    
    def get_color_for_risk(self, risk_level: str) -> Tuple[int, int, int]:
        """Get color for risk level"""
        return self.colors.get(risk_level, self.colors['safe'])
    
    def draw_box(
        self, 
        image: np.ndarray, 
        bbox: tuple, 
        color: Tuple[int, int, int],
        label: str = ""
    ):
        """
        Draw bounding box on image
        
        Args:
            image: Image to draw on
            bbox: Bounding box (x1, y1, x2, y2)
            color: Color (BGR)
            label: Label text
        """
        x1, y1, x2, y2 = bbox
        
        # Draw box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, self.box_thickness)
        
        if label:
            # Get text size
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.font_thickness
            )
            
            # Draw background
            cv2.rectangle(
                image,
                (x1, y1 - text_h - baseline - 10),
                (x1 + text_w + 10, y1),
                color,
                -1
            )
            
            # Draw text
            cv2.putText(
                image, label,
                (x1 + 5, y1 - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                (255, 255, 255),
                self.font_thickness
            )
    
    def draw_assessments(
        self, 
        image: np.ndarray, 
        assessments: List
    ) -> np.ndarray:
        """
        Draw risk assessments on image
        
        Args:
            image: Input image
            assessments: List of RiskAssessment objects
            
        Returns:
            Image with overlays
        """
        img = image.copy()
        
        for assessment in assessments:
            # Build label
            label_parts = []
            
            if self.show_track_id:
                label_parts.append(f"ID:{assessment.track_id}")
            
            label_parts.append(assessment.class_name)
            
            if self.show_distance and assessment.distance is not None:
                label_parts.append(f"{assessment.distance:.1f}m")
            
            label = " ".join(label_parts)
            
            # Get color based on risk
            color = self.get_color_for_risk(assessment.risk_level.value)
            
            # Draw box and label
            self.draw_box(img, assessment.bbox, color, label)
        
        return img
    
    def draw_fps(self, image: np.ndarray, fps: float):
        """Draw FPS counter"""
        text = f"FPS: {fps:.1f}"
        cv2.putText(
            image, text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )
    
    def draw_status(self, image: np.ndarray, status_text: str, y_offset: int = 70):
        """Draw status text"""
        cv2.putText(
            image, status_text,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
    
    def draw_stereo_lines(self, left_image: np.ndarray, right_image: np.ndarray, num_lines: int = 10) -> np.ndarray:
        """
        Draw horizontal lines to verify rectification
        
        Args:
            left_image: Left rectified image
            right_image: Right rectified image
            num_lines: Number of lines to draw
            
        Returns:
            Side-by-side image with lines
        """
        h, w = left_image.shape[:2]
        
        # Create side-by-side image
        combined = np.hstack([left_image, right_image])
        
        # Draw horizontal lines
        for i in range(num_lines):
            y = int((i + 1) * h / (num_lines + 1))
            cv2.line(combined, (0, y), (w * 2, y), (0, 255, 0), 1)
        
        return combined
    
    def create_depth_overlay(
        self, 
        rgb_image: np.ndarray, 
        depth_vis: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Create RGB image with depth overlay
        
        Args:
            rgb_image: RGB image
            depth_vis: Colored depth visualization
            alpha: Overlay transparency
            
        Returns:
            Blended image
        """
        return cv2.addWeighted(rgb_image, 1 - alpha, depth_vis, alpha, 0)
    
    def show(
        self, 
        left_image: np.ndarray,
        right_image: Optional[np.ndarray] = None,
        depth_vis: Optional[np.ndarray] = None,
        assessments: Optional[List] = None,
        fps: Optional[float] = None,
        status: Optional[str] = None
    ):
        """
        Display visualization
        
        Args:
            left_image: Left camera image
            right_image: Right camera image (optional)
            depth_vis: Depth visualization (optional)
            assessments: Risk assessments (optional)
            fps: FPS to display (optional)
            status: Status text (optional)
        """
        if not self.enabled:
            return
        
        # Draw assessments on left image
        display_image = left_image.copy()
        
        if assessments is not None:
            display_image = self.draw_assessments(display_image, assessments)
        
        # Draw FPS
        if self.show_fps and fps is not None:
            self.draw_fps(display_image, fps)
        
        # Draw status
        if status is not None:
            self.draw_status(display_image, status)
        
        # Prepare display based on mode
        if self.display_mode == 'both' and right_image is not None:
            display = np.hstack([display_image, right_image])
        elif self.display_mode == 'depth' and depth_vis is not None:
            display = np.hstack([display_image, depth_vis])
        elif self.display_mode == 'right' and right_image is not None:
            display = right_image
        else:
            display = display_image
        
        # Show
        cv2.imshow(self.window_name, display)
    
    def wait_key(self, delay: int = 1) -> int:
        """Wait for key press"""
        return cv2.waitKey(delay) & 0xFF
    
    def close(self):
        """Close visualization windows"""
        if self.enabled:
            cv2.destroyAllWindows()


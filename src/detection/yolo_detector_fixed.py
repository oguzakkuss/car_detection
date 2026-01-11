"""
YOLO Object Detector - Fixed Version

This module provides a YOLO-based object detector that works correctly with YOLOv8 models.
"""

import cv2
import numpy as np
import onnxruntime as ort
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

@dataclass
class Detection:
    """Represents a single object detection"""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    class_name: str

class YOLODetector:
    """YOLO-based object detector with fixed postprocessing"""
    
    # COCO class names
    COCO_CLASSES = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
        'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
        'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
        'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
        'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
        'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
        'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
        'toothbrush'
    ]
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize YOLO detector
        
        Args:
            config: Configuration dictionary containing:
                - model_path: Path to ONNX model
                - confidence_threshold: Minimum confidence for detections
                - nms_threshold: NMS threshold
                - target_classes: List of target class names
                - input_size: Input image size [width, height]
        """
        self.model_path = config['model_path']
        self.confidence_threshold = config['confidence_threshold']
        self.nms_threshold = config['nms_threshold']
        self.target_classes = config['target_classes']
        self.input_size = tuple(config['input_size'])  # (width, height)
        
        # Map class names to IDs
        self.target_class_ids = []
        for class_name in self.target_classes:
            if class_name in self.COCO_CLASSES:
                self.target_class_ids.append(self.COCO_CLASSES.index(class_name))
            else:
                print(f"Warning: Class '{class_name}' not found in COCO classes")
        
        # Initialize ONNX runtime session
        self.session = ort.InferenceSession(self.model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        
        print(f"YOLO Detector initialized:")
        print(f"  Model: {self.model_path}")
        print(f"  Input size: {self.input_size}")
        print(f"  Target classes: {self.target_classes}")
        print(f"  Target class IDs: {self.target_class_ids}")
        print(f"  Confidence threshold: {self.confidence_threshold}")
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """Preprocess image for YOLO inference
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Tuple of (preprocessed_blob, scale, padding)
        """
        h, w = image.shape[:2]
        target_w, target_h = self.input_size
        
        # Calculate scale and padding
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h))
        
        # Create padded image
        padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        pad_h = (target_h - new_h) // 2
        pad_w = (target_w - new_w) // 2
        padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
        
        # Convert to RGB and normalize
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        
        # Convert to CHW format
        blob = np.transpose(normalized, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        
        return blob, scale, (pad_w, pad_h)
    
    def _postprocess(
        self, 
        outputs: List[np.ndarray], 
        scale: float, 
        padding: Tuple[int, int],
        original_shape: Tuple[int, int]
    ) -> List[Detection]:
        """Postprocess YOLO outputs"""
        
        predictions = outputs[0]
        
        # YOLOv8 format: [1, 84, 8400] -> [8400, 84]
        if len(predictions.shape) == 3 and predictions.shape[1] == 84:
            predictions = predictions[0].T  # [8400, 84]
        else:
            predictions = predictions[0]  # [8400, 84]
        
        # Extract boxes and scores
        boxes = predictions[:, :4]  # x_center, y_center, width, height
        scores = predictions[:, 4:]  # class scores (80 classes)
        
        # Get class IDs and confidences
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        
        # Filter by confidence and target classes
        mask = confidences > self.confidence_threshold
        if len(self.target_class_ids) > 0:
            class_mask = np.isin(class_ids, self.target_class_ids)
            mask = mask & class_mask
        
        boxes = boxes[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]
        
        if len(boxes) == 0:
            return []
        
        # Convert boxes from center format to corner format
        x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2
        
        # Adjust for padding and scale
        pad_w, pad_h = padding
        x1 = (x1 - pad_w) / scale
        y1 = (y1 - pad_h) / scale
        x2 = (x2 - pad_w) / scale
        y2 = (y2 - pad_h) / scale
        
        # Clip to image boundaries
        h, w = original_shape
        x1 = np.clip(x1, 0, w)
        y1 = np.clip(y1, 0, h)
        x2 = np.clip(x2, 0, w)
        y2 = np.clip(y2, 0, h)
        
        # Apply NMS
        boxes_corners = np.column_stack([x1, y1, x2, y2])
        indices = cv2.dnn.NMSBoxes(
            boxes_corners.tolist(), 
            confidences.tolist(), 
            self.confidence_threshold, 
            self.nms_threshold
        )
        
        detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                bbox = (int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]))
                class_name = self.COCO_CLASSES[class_ids[i]]
                detection = Detection(
                    bbox=bbox,
                    confidence=confidences[i],
                    class_id=class_ids[i],
                    class_name=class_name
                )
                detections.append(detection)
        
        return detections
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """Detect objects in image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of Detection objects
        """
        # Preprocess
        blob, scale, padding = self.preprocess(image)
        
        # Run inference
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        
        # Postprocess
        detections = self._postprocess(outputs, scale, padding, image.shape[:2])
        
        return detections
    
    def draw_detections(self, image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw detections on image
        
        Args:
            image: Input image
            detections: List of detections
            
        Returns:
            Image with drawn detections
        """
        result = image.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            
            # Draw bounding box
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{detection.class_name} {detection.confidence:.2f}"
            cv2.putText(result, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return result

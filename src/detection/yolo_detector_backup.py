"""YOLO-based object detection using ONNX Runtime"""

import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass
import os

logger = logging.getLogger(__name__)

# COCO class names (80 classes)
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


@dataclass
class Detection:
    """Object detection result"""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str


class YOLODetector:
    """YOLO object detector using ONNX Runtime"""
    
    def __init__(self, config: dict):
        """
        Initialize YOLO detector
        
        Args:
            config: Detection configuration dictionary
        """
        self.model_path = config['model_path']
        self.confidence_threshold = config['confidence_threshold']
        self.nms_threshold = config['nms_threshold']
        self.input_size = tuple(config['input_size'])
        self.use_gpu = config.get('use_gpu', False)
        self.fp16 = config.get('fp16', False)
        
        # Filter target classes
        self.target_classes = config.get('target_classes', [])
        self.target_class_ids = [COCO_CLASSES.index(cls) for cls in self.target_classes if cls in COCO_CLASSES]
        
        # Load model
        self.session = None
        self._load_model()
        
        logger.info(f"YOLODetector initialized - Model: {self.model_path}")
        logger.info(f"Target classes: {self.target_classes}")
        logger.info(f"Using GPU: {self.use_gpu}, FP16: {self.fp16}")
    
    def _load_model(self):
        """Load ONNX model"""
        try:
            import onnxruntime as ort
            
            # Set providers
            providers = []
            if self.use_gpu:
                providers.append('CUDAExecutionProvider')
            providers.append('CPUExecutionProvider')
            
            # Session options
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            if not os.path.exists(self.model_path):
                logger.warning(f"Model file not found: {self.model_path}")
                logger.warning("Please download a YOLOv8 ONNX model and place it in the models directory")
                logger.warning("You can export from YOLOv8: from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx')")
                self.session = None
                return
            
            self.session = ort.InferenceSession(
                self.model_path,
                sess_options=sess_options,
                providers=providers
            )
            
            # Get input/output names
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [output.name for output in self.session.get_outputs()]
            
            logger.info(f"Model loaded successfully with providers: {self.session.get_providers()}")
            
        except ImportError:
            logger.error("ONNX Runtime not installed. Please install: pip install onnxruntime-gpu")
            self.session = None
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.session = None
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Preprocess image for YOLO
        
        Args:
            image: Input image (BGR)
            
        Returns:
            (preprocessed_image, scale_factor, (pad_w, pad_h))
        """
        # Get original size
        h, w = image.shape[:2]
        
        # Calculate scale and padding
        scale = min(self.input_size[0] / w, self.input_size[1] / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize
        resized = cv2.resize(image, (new_w, new_h))
        
        # Pad to input size
        pad_w = (self.input_size[0] - new_w) // 2
        pad_h = (self.input_size[1] - new_h) // 2
        
        padded = cv2.copyMakeBorder(
            resized, pad_h, self.input_size[1] - new_h - pad_h,
            pad_w, self.input_size[0] - new_w - pad_w,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        
        # Convert to RGB and normalize
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = blob.transpose(2, 0, 1)  # HWC to CHW
        blob = blob.astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)  # Add batch dimension
        
        return blob, scale, (pad_w, pad_h)
    
    def postprocess(
        self, 
        outputs: np.ndarray, 
        scale: float, 
        padding: Tuple[int, int],
        original_shape: Tuple[int, int]
    ) -> List[Detection]:
        """
        Postprocess YOLO outputs
        
        Args:
            outputs: Model outputs
            scale: Scale factor used in preprocessing
            padding: Padding used in preprocessing
            original_shape: Original image shape (h, w)
            
        Returns:
            List of detections
        """
        # YOLOv8 output format: [batch, 84, 8400] where 84 = 4 bbox + 80 classes
        # Or [batch, num_detections, 85] where 85 = 4 bbox + 1 conf + 80 classes
        
        predictions = outputs[0]
        
        # Handle different output formats
        if len(predictions.shape) == 3:
            if predictions.shape[1] == 84 or predictions.shape[1] > 100:
                # Format: [1, 84, 8400] - transpose to [8400, 84]
                predictions = predictions[0].T
            else:
                # Format: [1, 8400, 84]
                predictions = predictions[0]
        
        # Extract boxes and scores
        boxes = predictions[:, :4]  # x_center, y_center, width, height
        scores = predictions[:, 4:]  # class scores
        
        # Get class IDs and confidences
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        
        # Debug: Print some detection info
        if len(confidences) > 0:
            max_conf = np.max(confidences)
            above_thresh = np.sum(confidences > self.confidence_threshold)
            print(f"DEBUG: Max confidence: {max_conf:.3f}, Above threshold {self.confidence_threshold}: {above_thresh}")
        
        # Filter by confidence and target classes
        mask = confidences > self.confidence_threshold
        print(f"DEBUG: After confidence filter: {np.sum(mask)} detections")
        
        if len(self.target_class_ids) > 0:
            class_mask = np.isin(class_ids, self.target_class_ids)
            print(f"DEBUG: Target class IDs: {self.target_class_ids}")
            print(f"DEBUG: Found class IDs: {np.unique(class_ids[mask])}")
            print(f"DEBUG: After class filter: {np.sum(class_mask)} detections")
            mask = mask & class_mask
            print(f"DEBUG: Final mask: {np.sum(mask)} detections")
        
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
        boxes_for_nms = np.stack([x1, y1, x2, y2], axis=1)
        indices = cv2.dnn.NMSBoxes(
            boxes_for_nms.tolist(),
            confidences.tolist(),
            self.confidence_threshold,
            self.nms_threshold
        )
        
        # Create detection objects
        detections = []
        if len(indices) > 0:
            for idx in indices.flatten():
                detections.append(Detection(
                    bbox=(int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])),
                    confidence=float(confidences[idx]),
                    class_id=int(class_ids[idx]),
                    class_name=COCO_CLASSES[int(class_ids[idx])]
                ))
        
        return detections
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Detect objects in image
        
        Args:
            image: Input image (BGR)
            
        Returns:
            List of detections
        """
        if self.session is None:
            logger.warning("Model not loaded, returning empty detections")
            return []
        
        # Preprocess
        blob, scale, padding = self.preprocess(image)
        
        # Inference
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        
        # Postprocess
        detections = self.postprocess(outputs[0], scale, padding, image.shape[:2])
        
        return detections
    
    def draw_detections(
        self, 
        image: np.ndarray, 
        detections: List[Detection],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
        show_conf: bool = True
    ) -> np.ndarray:
        """
        Draw detections on image
        
        Args:
            image: Input image
            detections: List of detections
            color: Box color (BGR)
            thickness: Box thickness
            show_conf: Show confidence scores
            
        Returns:
            Image with drawn detections
        """
        img = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            
            # Draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label
            label = f"{det.class_name}"
            if show_conf:
                label += f" {det.confidence:.2f}"
            
            # Get text size for background
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            # Draw background
            cv2.rectangle(img, (x1, y1 - text_h - baseline - 5), (x1 + text_w, y1), color, -1)
            
            # Draw text
            cv2.putText(img, label, (x1, y1 - baseline - 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return img


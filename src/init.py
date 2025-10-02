"""
Number Plate Detection System
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "A comprehensive license plate detection system using YOLOv8 and Faster R-CNN"

from .yolo_detector import YOLODetector
from .faster_rcnn_detector import FasterRCNNDetector
from .ocr_processor import OCRProcessor
from .utils import draw_detections, save_results

__all__ = [
    'YOLODetector',
    'FasterRCNNDetector', 
    'OCRProcessor',
    'draw_detections',
    'save_results'
]
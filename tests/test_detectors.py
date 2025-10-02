import unittest
import cv2
import numpy as np
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from yolo_detector import YOLODetector
from faster_rcnn_detector import FasterRCNNDetector
from ocr_processor import OCRProcessor
from utils import calculate_iou, resize_image

class TestDetectors(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures"""
        # Create a test image
        self.test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Check if models exist
        self.yolo_model_exists = os.path.exists("models/best.pt")
        self.faster_rcnn_model_exists = os.path.exists("models/faster_rcnn_vehicle_plate2.pth")
    
    def test_iou_calculation(self):
        """Test IoU calculation"""
        box1 = [10, 10, 50, 50]
        box2 = [20, 20, 60, 60]
        
        iou = calculate_iou(box1, box2)
        self.assertGreaterEqual(iou, 0.0)
        self.assertLessEqual(iou, 1.0)
        
        # Test identical boxes
        iou_same = calculate_iou(box1, box1)
        self.assertEqual(iou_same, 1.0)
        
        # Test non-overlapping boxes
        box3 = [100, 100, 150, 150]
        iou_no_overlap = calculate_iou(box1, box3)
        self.assertEqual(iou_no_overlap, 0.0)
    
    def test_image_resize(self):
        """Test image resizing"""
        original_shape = self.test_image.shape
        resized = resize_image(self.test_image, max_size=300)
        
        self.assertLessEqual(max(resized.shape[:2]), 300)
        self.assertEqual(resized.shape[2], original_shape[2])
    
    def test_ocr_processor_initialization(self):
        """Test OCR processor initialization"""
        ocr = OCRProcessor()
        self.assertIsNotNone(ocr.reader)
    
    def test_ocr_text_correction(self):
        """Test license plate text correction"""
        ocr = OCRProcessor()
        
        test_cases = [
            ("l0122 cbr", "L0122 CBR"),
            ("4o22", "4O22"),
            ("ceb", "CEB"),
            ("  extra  spaces  ", "EXTRA SPACES")
        ]
        
        for input_text, expected in test_cases:
            corrected = ocr._correct_plate_text(input_text)
            self.assertEqual(corrected, expected)
    
    def test_ocr_validation(self):
        """Test license plate validation"""
        ocr = OCRProcessor()
        
        valid_plates = ["ABC123", "L0122 CBR", "AB-123-CD"]
        invalid_plates = ["", "A", "ABC", "123", "TOO_LONG_PLATE_NUMBER"]
        
        for plate in valid_plates:
            self.assertTrue(ocr._is_valid_plate(plate), f"Should be valid: {plate}")
        
        for plate in invalid_plates:
            self.assertFalse(ocr._is_valid_plate(plate), f"Should be invalid: {plate}")
    
    @unittest.skipIf(not os.path.exists("models/best.pt"), "YOLO model not found")
    def test_yolo_detector(self):
        """Test YOLO detector initialization and detection"""
        detector = YOLODetector("models/best.pt")
        
        # Test model info
        info = detector.get_model_info()
        self.assertEqual(info['model_type'], 'YOLOv8')
        self.assertIsInstance(info['classes'], dict)
        
        # Test detection
        detections, annotated_image = detector.detect(self.test_image)
        self.assertIsInstance(detections, list)
        self.assertIsInstance(annotated_image, np.ndarray)
    
    @unittest.skipIf(not os.path.exists("models/faster_rcnn_vehicle_plate2.pth"), "Faster R-CNN model not found")
    def test_faster_rcnn_detector(self):
        """Test Faster R-CNN detector initialization and detection"""
        detector = FasterRCNNDetector("models/faster_rcnn_vehicle_plate2.pth")
        
        # Test model info
        info = detector.get_model_info()
        self.assertEqual(info['model_type'], 'Faster R-CNN')
        
        # Test detection
        detections, annotated_image = detector.detect(self.test_image)
        self.assertIsInstance(detections, list)
        self.assertIsInstance(annotated_image, np.ndarray)

if __name__ == '__main__':
    # Create test models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    unittest.main()
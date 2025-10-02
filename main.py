#!/usr/bin/env python3
"""
Number Plate Detection System
Author: Your Name
Version: 1.0.0
"""

import argparse
import cv2
import os
import json
from datetime import datetime
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from src.yolo_detector import YOLODetector
    from src.faster_rcnn_detector import FasterRCNNDetector
    from src.ocr_processor import OCRProcessor
    from src.utils import draw_detections, save_results
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Please make sure all dependencies are installed and src/ directory exists")
    sys.exit(1)

def process_image(detector, ocr_processor, image_path, output_dir, conf_threshold):
    """Process a single image"""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return
    
    # Run detection
    detections, annotated_image = detector.detect(image, conf_threshold)
    
    # Run OCR on detected plates
    results = []
    for detection in detections:
        x1, y1, x2, y2 = detection['box']
        plate_crop = image[y1:y2, x1:x2]
        
        plate_text, ocr_confidence = ocr_processor.read_plate(plate_crop)
        
        result = {
            'box': detection['box'],
            'detection_confidence': detection['confidence'],
            'plate_text': plate_text,
            'ocr_confidence': ocr_confidence,
            'timestamp': datetime.now().isoformat()
        }
        results.append(result)
        
        # Draw OCR result on image
        if plate_text != "No plate":
            cv2.putText(annotated_image, f"{plate_text} ({ocr_confidence:.2f})", 
                       (x1, y2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Save results
    filename = os.path.basename(image_path)
    output_path = os.path.join(output_dir, filename)
    cv2.imwrite(output_path, annotated_image)
    
    # Save JSON results
    json_path = os.path.join(output_dir, f"results_{os.path.splitext(filename)[0]}.json")
    save_results(results, json_path)
    
    print(f"Processed {filename}: Found {len(results)} plates")
    for i, result in enumerate(results):
        print(f"  Plate {i+1}: '{result['plate_text']}' (Det: {result['detection_confidence']:.3f}, OCR: {result['ocr_confidence']:.3f})")

def process_webcam(detector, ocr_processor, output_dir, conf_threshold):
    """Process webcam feed"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Webcam started. Press 'q' to quit, 's' to save frame")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Run detection
        detections, annotated_frame = detector.detect(frame, conf_threshold)
        
        # Run OCR on detections
        for detection in detections:
            x1, y1, x2, y2 = detection['box']
            plate_crop = frame[y1:y2, x1:x2]
            
            plate_text, ocr_confidence = ocr_processor.read_plate(plate_crop)
            
            if plate_text != "No plate":
                cv2.putText(annotated_frame, f"{plate_text} ({ocr_confidence:.2f})", 
                           (x1, y2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow('Number Plate Detection', annotated_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(output_dir, f"webcam_capture_{timestamp}.jpg")
            cv2.imwrite(save_path, annotated_frame)
            print(f"Frame saved: {save_path}")
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description='Number Plate Detection System')
    parser.add_argument('--model', type=str, default='yolo', 
                       choices=['yolo', 'faster_rcnn'], help='Model to use')
    parser.add_argument('--source', type=str, required=True, 
                       help='Image path, video path, or "webcam" for camera')
    parser.add_argument('--output', type=str, default='output', 
                       help='Output directory')
    parser.add_argument('--conf', type=float, default=0.25, 
                       help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Initialize detector
    try:
        if args.model == 'yolo':
            detector = YOLODetector("models/best.pt")
        else:
            detector = FasterRCNNDetector("models/faster_rcnn_vehicle_plate2.pth")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please make sure model files exist in the models/ directory")
        return
    
    # Initialize OCR
    ocr_processor = OCRProcessor()
    
    print(f"Number Plate Detection System")
    print(f"Model: {args.model.upper()}")
    print(f"Source: {args.source}")
    print(f"Confidence threshold: {args.conf}")
    print("-" * 50)
    
    # Process source
    try:
        if args.source.lower() == 'webcam':
            process_webcam(detector, ocr_processor, args.output, args.conf)
        elif args.source.endswith(('.jpg', '.png', '.jpeg')):
            process_image(detector, ocr_processor, args.source, args.output, args.conf)
        else:
            print("Error: Unsupported source type. Use webcam or image file.")
    except Exception as e:
        print(f"Error during processing: {e}")

if __name__ == "__main__":
    main()
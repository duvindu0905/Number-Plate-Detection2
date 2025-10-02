import cv2
import json
import os
import numpy as np
from datetime import datetime
from typing import List, Dict, Any

def draw_detections(image: np.ndarray, detections: List[Dict], ocr_results: List[Dict] = None) -> np.ndarray:
    """
    Draw detection boxes and OCR results on image
    
    Args:
        image: Input image
        detections: List of detection dictionaries
        ocr_results: List of OCR result dictionaries
        
    Returns:
        Annotated image
    """
    annotated_image = image.copy()
    
    for i, detection in enumerate(detections):
        x1, y1, x2, y2 = detection['box']
        confidence = detection['confidence']
        
        # Draw detection box
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw confidence
        label = f"Plate: {confidence:.2f}"
        cv2.putText(annotated_image, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw OCR result if available
        if ocr_results and i < len(ocr_results):
            ocr_result = ocr_results[i]
            plate_text = ocr_result.get('plate_text', 'No plate')
            ocr_confidence = ocr_result.get('ocr_confidence', 0.0)
            
            if plate_text != "No plate":
                ocr_label = f"{plate_text} ({ocr_confidence:.2f})"
                cv2.putText(annotated_image, ocr_label, (x1, y2+25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    return annotated_image

def save_results(results: List[Dict], filepath: str):
    """
    Save detection results to JSON file
    
    Args:
        results: List of result dictionaries
        filepath: Output file path
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'total_detections': len(results),
        'plates_with_text': len([r for r in results if r.get('plate_text', 'No plate') != 'No plate']),
        'results': results
    }
    
    with open(filepath, 'w') as f:
        json.dump(output_data, f, indent=2)

def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    try:
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except ImportError:
        print("PyYAML not installed. Using default configuration.")
        return {}
    except FileNotFoundError:
        print(f"Config file {config_path} not found. Using default configuration.")
        return {}

def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """
    Calculate Intersection over Union (IoU) between two boxes
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
        
    Returns:
        IoU score
    """
    x11, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection area
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    # Calculate union area
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def resize_image(image: np.ndarray, max_size: int = 1024) -> np.ndarray:
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: Input image
        max_size: Maximum dimension size
        
    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    
    if max(h, w) <= max_size:
        return image
    
    scale = max_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

def create_video_writer(output_path: str, frame_size: tuple, fps: int = 30):
    """
    Create video writer object
    
    Args:
        output_path: Output video path
        frame_size: (width, height) of frames
        fps: Frames per second
        
    Returns:
        VideoWriter object
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(output_path, fourcc, fps, frame_size)
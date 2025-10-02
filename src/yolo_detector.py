from ultralytics import YOLO
import cv2
import numpy as np

class YOLODetector:
    def __init__(self, model_path):
        """
        Initialize YOLOv8 detector
        
        Args:
            model_path (str): Path to YOLO model file (.pt)
        """
        self.model = YOLO(model_path)
        self.model.fuse()  # Optimize model
        
    def detect(self, image, conf_threshold=0.25):
        """
        Detect license plates in image
        
        Args:
            image: Input image (BGR format)
            conf_threshold: Confidence threshold
            
        Returns:
            detections: List of detection dictionaries
            annotated_image: Image with drawn detections
        """
        # Run inference
        results = self.model.predict(image, conf=conf_threshold, verbose=False)
        
        detections = []
        annotated_image = results[0].plot()  # Get annotated image
        
        # Extract detections
        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy()
            
            for box, conf, cls in zip(boxes, confs, classes):
                x1, y1, x2, y2 = map(int, box)
                
                detections.append({
                    'box': [x1, y1, x2, y2],
                    'confidence': float(conf),
                    'class_id': int(cls),
                    'class_name': self.model.names[int(cls)]
                })
                
        return detections, annotated_image
    
    def get_model_info(self):
        """Get model information"""
        return {
            'model_type': 'YOLOv8',
            'classes': self.model.names,
            'input_shape': self.model.model.args.get('imgsz', 640)
        }
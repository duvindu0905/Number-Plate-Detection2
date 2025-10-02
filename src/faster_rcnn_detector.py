import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import cv2
import numpy as np
from PIL import Image

class FasterRCNNDetector:
    def __init__(self, model_path):
        """
        Initialize Faster R-CNN detector
        
        Args:
            model_path (str): Path to Faster R-CNN model file (.pth)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._create_model(num_classes=2)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor()
        ])
        
    def _create_model(self, num_classes):
        """Create Faster R-CNN model architecture"""
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features
        backbone.out_channels = 1280

        anchor_generator = AnchorGenerator(
            sizes=((32, 64, 128, 256, 512),),
            aspect_ratios=((0.5, 1.0, 2.0),)
        )

        roi_pooler = torchvision.ops.MultiScaleRoIAlign(
            featmap_names=['0'],
            output_size=7,
            sampling_ratio=2
        )

        model = FasterRCNN(
            backbone,
            num_classes=num_classes,
            rpn_anchor_generator=anchor_generator,
            box_roi_pool=roi_pooler
        )
        return model
    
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
        # Convert BGR to RGB and PIL Image
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        
        # Transform
        img_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(img_tensor)
        
        # Process outputs
        boxes = outputs[0]['boxes'].cpu().numpy()
        scores = outputs[0]['scores'].cpu().numpy()
        labels = outputs[0]['labels'].cpu().numpy()
        
        # Filter by confidence
        conf_mask = scores >= conf_threshold
        boxes = boxes[conf_mask]
        scores = scores[conf_mask]
        labels = labels[conf_mask]
        
        detections = []
        annotated_image = image.copy()
        
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            score = float(scores[i])
            label = int(labels[i])
            
            # Add padding to detection
            pad_x = int(0.1 * (x2 - x1))
            pad_y = int(0.1 * (y2 - y1))
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(image.shape[1], x2 + pad_x)
            y2 = min(image.shape[0], y2 + pad_y)
            
            detections.append({
                'box': [x1, y1, x2, y2],
                'confidence': score,
                'class_id': label,
                'class_name': 'license_plate' if label == 1 else 'vehicle'
            })
            
            # Draw detection on image
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_image, f'Plate: {score:.2f}', 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
        return detections, annotated_image
    
    def get_model_info(self):
        """Get model information"""
        return {
            'model_type': 'Faster R-CNN',
            'backbone': 'MobileNetV2',
            'device': str(self.device)
        }
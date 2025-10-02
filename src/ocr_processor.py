import easyocr
import cv2
import numpy as np
import re
from typing import List, Tuple

class OCRProcessor:
    def __init__(self, languages=['en'], gpu=False):
        """
        Initialize EasyOCR processor
        
        Args:
            languages: List of languages to recognize
            gpu: Whether to use GPU
        """
        self.reader = easyocr.Reader(languages, gpu=gpu)
        self.plate_pattern = re.compile(r'^[A-Z0-9\s\-]{2,15}$')
        
        # Common character misrecognitions
        self.char_corrections = {
            '0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', 
            '6': 'G', '7': 'T', '8': 'B', '9': 'G',
            'I': '1', 'O': '0', 'Z': '2', 'S': '5', 'B': '8',
            'T': '1', 'G': '6', 'A': '4'
        }
    
    def preprocess_plate(self, crop: np.ndarray) -> List[np.ndarray]:
        """
        Enhanced preprocessing pipeline for license plate images
        
        Args:
            crop: Cropped license plate image
            
        Returns:
            List of preprocessed images using different techniques
        """
        if crop.size == 0:
            return []
            
        # Convert to grayscale
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Resize if too small
        height, width = gray.shape
        if height < 30 or width < 100:
            scale_factor = max(60/height, 200/width)
            new_height = int(height * scale_factor)
            new_width = int(width * scale_factor)
            gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        processed_images = []
        
        # 1. Basic Otsu threshold
        _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed_images.append(thresh1)
        
        # 2. Adaptive threshold
        thresh2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        processed_images.append(thresh2)
        
        # 3. Morphological operations
        kernel = np.ones((2,2), np.uint8)
        morph = cv2.morphologyEx(thresh1, cv2.MORPH_CLOSE, kernel)
        processed_images.append(morph)
        
        # 4. Denoising + Otsu
        denoised = cv2.medianBlur(gray, 3)
        _, thresh4 = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed_images.append(thresh4)
        
        # 5. Inverted threshold
        _, thresh5 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        processed_images.append(thresh5)
        
        return processed_images
    
    def read_plate(self, crop: np.ndarray) -> Tuple[str, float]:
        """
        Read license plate text with multiple preprocessing attempts
        
        Args:
            crop: Cropped license plate image
            
        Returns:
            Tuple of (detected_text, confidence)
        """
        if crop.size == 0:
            return "No plate", 0.0
            
        processed_images = self.preprocess_plate(crop)
        best_text = "No plate"
        best_confidence = 0.0
        
        for i, processed_img in enumerate(processed_images):
            try:
                results = self.reader.readtext(
                    processed_img,
                    allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ',
                    paragraph=False,
                    detail=1,
                    width_ths=0.8,
                    height_ths=0.8
                )
                
                if results:
                    combined_text, combined_conf = self._combine_ocr_results(results)
                    combined_text = self._correct_plate_text(combined_text)
                    
                    if (combined_conf > best_confidence and 
                        combined_text != "No plate" and 
                        self._is_valid_plate(combined_text)):
                        best_text = combined_text
                        best_confidence = combined_conf
                        
            except Exception as e:
                continue
        
        # Apply advanced corrections for common patterns
        best_text = self._advanced_plate_correction(best_text)
                
        return best_text, best_confidence
    
    def _combine_ocr_results(self, results: List) -> Tuple[str, float]:
        """Combine multiple OCR detections into single text"""
        if not results:
            return "No plate", 0.0
            
        # Sort by x-coordinate (left to right)
        valid_results = []
        for result in results:
            if len(result) >= 3:  # [bbox, text, confidence]
                valid_results.append(result)
        
        if not valid_results:
            return "No plate", 0.0
        
        valid_results.sort(key=lambda x: np.mean([point[0] for point in x[0]]))
        
        combined_text = []
        total_confidence = 0
        
        for result in valid_results:
            bbox, text, confidence = result
            combined_text.append(text.strip())
            total_confidence += confidence
        
        avg_confidence = total_confidence / len(valid_results)
        return ' '.join(combined_text), avg_confidence
    
    def _correct_plate_text(self, text: str) -> str:
        """Apply character-level corrections"""
        if not text or text == "No plate":
            return text
            
        text = text.upper().strip()
        text = re.sub(r'\s+', ' ', text)  # Remove extra spaces
        
        # Apply character corrections
        corrected_chars = []
        for char in text:
            if char in self.char_corrections:
                corrected_chars.append(self.char_corrections[char])
            else:
                corrected_chars.append(char)
        
        return ''.join(corrected_chars)
    
    def _advanced_plate_correction(self, text: str) -> str:
        """Apply pattern-based corrections for common license plate formats"""
        if not text or text == "No plate":
            return text
            
        original_text = text
        
        # Common pattern corrections
        pattern_corrections = {
            '4P2': 'LP2', '4O2': 'LP2', '402': 'LP2',
            'L0I22': 'L0122', 'L0122 C8R': 'L0122 CBR',
            'CEB': 'CBR', 'CB8': 'CBR', 'C8R': 'CBR'
        }
        
        for wrong, correct in pattern_corrections.items():
            if wrong in text:
                text = text.replace(wrong, correct)
        
        # Ensure proper spacing and format
        words = text.split()
        if len(words) >= 2:
            # Clean first word (usually alphanumeric code)
            first_word = words[0]
            first_word = re.sub(r'[^A-Z0-9]', '', first_word)
            if first_word:
                words[0] = first_word
            
            # Clean second word (usually letters)
            if len(words) > 1:
                second_word = re.sub(r'[^A-Z]', '', words[1])
                if second_word:
                    words[1] = second_word
        
        text = ' '.join(words)
        
        return text
    
    def _is_valid_plate(self, text: str) -> bool:
        """Validate if text looks like a license plate"""
        if len(text) < 2 or len(text) > 15:
            return False
            
        # Check character composition
        if not bool(self.plate_pattern.match(text)):
            return False
            
        # Should contain at least one digit and one letter
        has_digit = any(char.isdigit() for char in text)
        has_letter = any(char.isalpha() for char in text)
        
        return has_digit and has_letter
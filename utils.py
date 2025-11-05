"""
Utility functions for image preprocessing and model inference
"""

import cv2
import numpy as np
from PIL import Image, ImageOps
import tempfile
import os


def preprocess_image(image_path, target_size=(224, 224)):
    """
    Preprocess image for model inference
    - Load image
    - Convert to RGB
    - Resize to target size
    - Normalize to [0, 1]
    
    Args:
        image_path (str): Path to image file
        target_size (tuple): Target image size (height, width)
    
    Returns:
        np.ndarray: Preprocessed image array
    """
    try:
        # Open image
        img = Image.open(image_path)
        
        # Convert to RGB (handles RGBA, grayscale, etc.)
        img = img.convert("RGB")
        
        # Respect EXIF orientation
        img = ImageOps.exif_transpose(img)
        
        # Center crop to square
        w, h = img.size
        s = min(w, h)
        left = (w - s) // 2
        top = (h - s) // 2
        img = img.crop((left, top, left + s, top + s))
        
        # Resize to target size
        img = img.resize(target_size, Image.BILINEAR)
        
        # Convert to numpy array
        img_array = np.array(img, dtype=np.float32)
        
        # Normalize to [0, 1]
        img_array = img_array / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    except Exception as e:
        raise ValueError(f"Error preprocessing image: {str(e)}")


def preprocess_dicom(dicom_path, target_size=(224, 224)):
    """
    Preprocess DICOM image for model inference
    
    Args:
        dicom_path (str): Path to DICOM file
        target_size (tuple): Target image size
    
    Returns:
        np.ndarray: Preprocessed image array
    """
    try:
        try:
            import pydicom
        except ImportError:
            raise ImportError("pydicom not installed. Install with: pip install pydicom")
        
        # Read DICOM file
        dicom_data = pydicom.dcmread(dicom_path)
        
        # Get pixel array
        pixel_array = dicom_data.pixel_array
        
        # Normalize to [0, 255]
        if pixel_array.max() > 255:
            pixel_array = ((pixel_array - pixel_array.min()) / 
                          (pixel_array.max() - pixel_array.min()) * 255).astype(np.uint8)
        else:
            pixel_array = pixel_array.astype(np.uint8)
        
        # Convert grayscale to RGB (duplicate channels)
        if len(pixel_array.shape) == 2:
            pixel_array = np.stack([pixel_array] * 3, axis=-1)
        
        # Convert to PIL Image
        img = Image.fromarray(pixel_array)
        
        # Resize
        img = img.resize(target_size, Image.BILINEAR)
        
        # Convert to numpy array and normalize
        img_array = np.array(img, dtype=np.float32) / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    except Exception as e:
        raise ValueError(f"Error preprocessing DICOM: {str(e)}")


def get_file_extension(filename):
    """Get file extension"""
    return os.path.splitext(filename)[1].lower()


def save_uploaded_file(file, temp_dir='./temp_uploads'):
    """
    Save uploaded file to temporary directory
    
    Args:
        file: Flask file object
        temp_dir (str): Directory to save file
    
    Returns:
        str: Path to saved file
    """
    os.makedirs(temp_dir, exist_ok=True)
    filename = file.filename
    filepath = os.path.join(temp_dir, filename)
    file.save(filepath)
    return filepath


def cleanup_file(filepath):
    """Remove temporary file"""
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
    except:
        pass

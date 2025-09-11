import torch
import numpy as np
from torchvision import transforms
import torchxrayvision as xrv
from typing import Tuple
import cv2
from PIL import Image
import torch.nn.functional as F
import warnings

device = torch.device("mps" if torch.has_mps else "cuda" if torch.cuda.is_available() else "cpu")

_model = None
class PSPNetPatched(xrv.baseline_models.chestx_det.PSPNet):
    """
    Custom PSPNet that replaces deprecated F.upsample with F.interpolate for compatibility.
    """
    def forward(self, x):
        # This is a copy of the original PSPNet forward, but with F.interpolate
        inp_shape = x.shape[2:]
        features = self.feature_extractor(x)
        x = self.psp(features)
        x = self.drop_1(x)
        x = self.final(x)
        # Use F.interpolate instead of F.upsample
        x = F.interpolate(x, size=inp_shape, mode="bilinear")
        return x

def monkeypatch_torch_upsample():
    """Monkey-patch torch.nn.functional.upsample to use interpolate instead."""
    import torch.nn.functional as F
    if hasattr(F, "upsample"):
        F.upsample = lambda input, size=None, scale_factor=None, mode="nearest", align_corners=None: F.interpolate(
            input, size=size, scale_factor=scale_factor, mode=mode, align_corners=align_corners
        )

# Try monkeypatching before model load
monkeypatch_torch_upsample()

def get_model() -> torch.nn.Module:
    global _model
    if _model is None:
        try:
            _model = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
        except Exception as e:
            warnings.warn(f"Custom monkeypatch failed: {e}. Reverting to original PSPNet and will suppress warnings.")
            _model = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
            warnings.filterwarnings(
                "ignore",
                message=".*`nn.functional.upsample` is deprecated.*",
                category=UserWarning,
            )
    return _model

# Enhanced preprocessing pipeline (kept for potential future use)
# def robust_normalize(image: np.ndarray) -> np.ndarray:
    """Apply robust normalization with contrast enhancement."""
    # Convert to float32
    img = image.astype(np.float32)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    
    # Handle different input ranges
    if img.max() > 255:
        # Likely DICOM HU values
        img = np.clip(img, -1024, 1024)  # Clip extreme values
        img = (img - img.min()) / (img.max() - img.min()) * 255
    
    # Ensure uint8 for CLAHE
    img_uint8 = img.astype(np.uint8)
    
    # Apply CLAHE
    img_enhanced = clahe.apply(img_uint8).astype(np.float32)
    
    # Robust percentile-based normalization
    p2, p98 = np.percentile(img_enhanced, (2, 98))
    img_normalized = np.clip((img_enhanced - p2) / (p98 - p2), 0, 1)
    
    return img_normalized

# More flexible spatial preprocessing (kept for potential future use)
# def smart_resize_and_crop(image: np.ndarray, target_size: int = 512) -> np.ndarray:
    """Intelligently resize and crop while preserving anatomy."""
    h, w = image.shape
    
    # Calculate aspect ratio
    aspect_ratio = w / h
    
    # Different strategies based on image orientation
    if aspect_ratio > 1.5:  # Very wide image
        # Likely includes extra equipment, crop to center
        crop_width = int(h * 1.2)  # Allow some width
        start_x = max(0, (w - crop_width) // 2)
        end_x = min(w, start_x + crop_width)
        image = image[:, start_x:end_x]
    elif aspect_ratio < 0.7:  # Very tall image
        # Crop to focus on chest area (upper 80%)
        crop_height = int(h * 0.8)
        image = image[:crop_height, :]
    
    # Resize to target size while maintaining aspect ratio
    h_new, w_new = image.shape
    if h_new != w_new:
        # Pad to square
        max_dim = max(h_new, w_new)
        padded = np.zeros((max_dim, max_dim), dtype=image.dtype)
        
        # Center the image
        start_h = (max_dim - h_new) // 2
        start_w = (max_dim - w_new) // 2
        padded[start_h:start_h + h_new, start_w:start_w + w_new] = image
        image = padded
    
    # Resize to target size
    if image.shape[0] != target_size:
        image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)
    
    return image

def preprocess_segmentation(image: np.ndarray) -> torch.Tensor:
    """
    Preprocessing for segmentation that follows TorchXRayVision standards.

    Args:
        image: 2D numpy array (H, W), grayscale

    Returns:
        Tensor: (1, 1, 512, 512)
    """
    # Step 1: Resize to 512x512
    if image.shape != (512, 512):
        img_pil = Image.fromarray(image)
        img_pil = img_pil.resize((512, 512), Image.LANCZOS)
        processed_img = np.array(img_pil)
    else:
        processed_img = image.copy()
    
    # Step 2: Convert to float32 and normalize similar to TorchXRayVision standard
    processed_img = processed_img.astype(np.float32)
    
    # TorchXRayVision expects images normalized like DICOM HU values
    # For regular 8-bit images, map [0,255] to approximate DICOM range
    if processed_img.max() <= 255:
        # Normalize to [0, 1] first
        processed_img = processed_img / 255.0
        # Map to DICOM-like range: soft tissue ~50 HU, air ~-1000 HU, bone ~1000 HU
        # For chest X-rays, map [0,1] to [-1000, 400] approximately
        processed_img = (processed_img * 1400) - 1000
    
    # Step 3: Add channel dimension and convert to tensor
    if processed_img.ndim == 2:
        processed_img = processed_img[None, ...]  # (1, H, W)
    
    tensor = torch.from_numpy(processed_img).unsqueeze(0).float().to(device)  # (1, 1, H, W)
    return tensor

def post_process_segmentation(probs: np.ndarray, confidence_threshold: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Post-process segmentation results with minimal filtering to preserve quality.
    
    Args:
        probs: (14, 512, 512) probability maps
        confidence_threshold: Threshold for noise removal
    
    Returns:
        Tuple of (processed_probs, confidence_mask)
    """
    processed_probs = probs.copy()
    
    # Apply gentle morphological operations only to remove obvious noise
    for i in range(len(processed_probs)):
        # Only process if there are reasonable predictions
        if processed_probs[i].max() > confidence_threshold:
            # Convert to binary mask for morphological operations
            binary_mask = (processed_probs[i] > confidence_threshold).astype(np.uint8)
            
            # Very gentle morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            
            # Remove very small noise only
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # Apply the cleaned mask back to probabilities (preserve original values)
            processed_probs[i] = processed_probs[i] * binary_mask
    
    # Create confidence mask based on overall prediction quality
    confidence_mask = np.max(processed_probs[[4, 5, 8]], axis=0)  # Focus on lungs and heart
    
    return processed_probs, confidence_mask

def segment_anatomy(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    Segment anatomical regions from a CXR image with enhanced processing.

    Args:
        image (np.ndarray): 2D grayscale image

    Returns:
        Tuple:
            - mask: (512, 512) integer mask [0-13]
            - probs: (14, 512, 512) probability map
            - targets: List[str] of class names
    """
    model = get_model()
    
    # Enhanced preprocessing
    tensor_img = preprocess_segmentation(image)
    
    with torch.inference_mode():
        logits = model(tensor_img)  # shape: (1, 14, 512, 512)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        
        # Post-process for better quality
        processed_probs, confidence_mask = post_process_segmentation(probs)
        
        # Create mask with confidence-based thresholding
        mask = np.zeros((512, 512), dtype=np.uint8)
        
        # Use more appropriate thresholds for different anatomical structures
        thresholds = {
            4: 0.3,   # Left Lung
            5: 0.3,   # Right Lung  
            8: 0.2,   # Heart
            10: 0.2,  # Facies Diaphragmatica
            11: 0.2,  # Mediastinum
        }
        
        # Apply thresholds and create final mask
        for class_idx in [4, 5, 8, 10, 11]:  # Include more anatomical structures
            threshold = thresholds.get(class_idx, 0.3)
            class_mask = processed_probs[class_idx] > threshold
            mask[class_mask] = class_idx
        
        # Use processed probabilities for output
        final_probs = processed_probs
        
    return mask, final_probs, model.targets

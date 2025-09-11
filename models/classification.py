"""
============================
 • TorchXRayVision DenseNet-121 (densenet121-res224-all)
 • batch inference
 • Returns calibrated probabilities using official TorchXRayVision calibration
"""

from __future__ import annotations
import os, pathlib
from typing import Dict, List, Union, Optional

import numpy as np
import torch
import torchxrayvision as xrv
import torchvision
import torchvision.transforms as T
import skimage.io as skio

from .calibration import TorchXRayVisionCalibration

# ─────────────────────────  Globals  ────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# XRV centre-crop & 224-resize (operates on C×H×W numpy array)
CENTER_RESIZE = T.Compose([
    xrv.datasets.XRayCenterCrop(),
    xrv.datasets.XRayResizer(224)
])

# Pathology list (order of network outputs)
PATHOLOGIES: List[str] = xrv.datasets.default_pathologies  # len = 18

# ───────────────────  Model singleton  ──────────────────────────
_densenet121_model: Optional[torch.nn.Module] = None   # float32 model
_calibration: Optional[TorchXRayVisionCalibration] = None  # calibration system

def _load_model() -> torch.nn.Module:
    global _densenet121_model, _calibration
    if _densenet121_model is None:
        print("[classification] loading DenseNet-121 …")
        print("[classification] weights=\"densenet121-res224-all\"")
        _densenet121_model = xrv.models.DenseNet(weights="densenet121-res224-all").to(DEVICE)
        _densenet121_model.eval()                             # inference mode
        
        # Initialize calibration system
        _calibration = TorchXRayVisionCalibration(_densenet121_model.pathologies)
        print("[classification] initialized TorchXRayVision calibration system : ", _calibration)
        
        # warm-up (1 dummy forward to compile kernels)
        dummy = torch.zeros(1, 1, 224, 224, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            _densenet121_model(dummy)
    return _densenet121_model

def get_model():
    """Return the loaded classification model for external use."""
    return _load_model()

def get_calibration():
    """Return the calibration system for external use."""
    _load_model()  # Ensure model and calibration are loaded
    return _calibration

# ───────────────────  Image prep  ───────────────────────────────
def _prepare(img: np.ndarray) -> torch.Tensor:
    """
    img : H×W or H×W×3 uint8 / float
    returns float32 tensor (C,224,224) on CPU
    
    Uses exact same preprocessing as official TorchXRayVision validation workflow.
    """
    # Normalize to [-1024, 1024] range
    img = xrv.datasets.normalize(img, 255)
    
    # Convert to 2D grayscale if needed
    if len(img.shape) > 2:
        img = img[:, :, 0]
    if len(img.shape) < 2:
        raise ValueError("Image must be at least 2D")
    
    # Add channel dimension: H×W → 1×H×W
    img = img[None, :, :]
    
    # Resize to 224×224 using bilinear interpolation (matching validation script)
    transform = torch.nn.Sequential(
        torch.nn.Upsample(size=224, mode='bilinear', align_corners=False)
    )
    img_tensor = transform(torch.from_numpy(img).unsqueeze(0)).squeeze(0)  # Remove batch dim
    
    return img_tensor.float()  # Return as (1, 224, 224) float32 tensor

# ───────────────────  Public helpers  ───────────────────────────
NP_OR_PATH = Union[str, pathlib.Path, np.ndarray]

def classify_image(img: NP_OR_PATH) -> Dict[str, float]:
    """Single-image convenience wrapper - returns raw model probabilities."""
    # Load image if it's a path
    if isinstance(img, (str, pathlib.Path)):
        img_array = skio.imread(str(img))
    else:
        img_array = np.asarray(img)
    
    # Normalize the image
    img_array = xrv.datasets.normalize(img_array, 255)  # convert 8-bit image to [-1024, 1024] range

    # Check if the image is grayscale and add a dimension if needed
    if len(img_array.shape) == 2:
        img_array = img_array[None, ...]  # Add channel dimension
    else:
        img_array = img_array.mean(2)[None, ...]  # Convert to single color channel

    # Apply the transformations
    transform = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])
    img_array = transform(img_array)
    
    # Convert to tensor
    img_tensor = torch.from_numpy(img_array)

    # Load the model and run inference
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    with torch.no_grad():
        outputs = model(img_tensor[None, ...])  # Add batch dimension for model inference

    # Get logits and probabilities
    logits = outputs[0].cpu().numpy()
    probabilities = torch.sigmoid(outputs[0]).cpu().numpy()
    probs = {cls: float(prob) for cls, prob in zip(model.pathologies, probabilities)}

    # Debug: print logits and probabilities
    print("DEBUG: Logits and probabilities (raw model output)")
    for cls, logit, prob in zip(model.pathologies, logits, probs.values()):
        print(f"{cls:20} | logit: {logit:.4f} | prob: {prob:.4f}")

    return probs  # Return raw uncalibrated probabilities as a dict of floats


def classify_batch(imgs: List[NP_OR_PATH], apply_op_norm: bool = True, threshold_type: str = "ppv80") -> List[Dict[str, float]]:
    """
    imgs : list of paths or numpy arrays
    returns list of dicts (len == len(imgs)) with raw uncalibrated probabilities
    """
    # prepare on CPU to avoid host-to-device bottleneck
    def _load_img(x):
        if isinstance(x, (str, pathlib.Path)):
            return skio.imread(str(x))
        return np.asarray(x)
    
    # Use classify_image for each image in the batch and convert output to dict of floats
    results = [classify_image(_load_img(x)) for x in imgs]

    return results



def classify_image_calibrated(img: NP_OR_PATH, apply_op_norm: bool = True, 
                            threshold_type: str = "ppv80") -> Dict[str, Union[float, int]]:
    """
    Single-image classification with official TorchXRayVision calibration.
    
    Args:
        img: Input image (path or numpy array)
        apply_op_norm: Whether to apply operating point normalization
        threshold_type: "op" for optimal thresholds, "ppv80" for high precision (default)
        
    Returns:
        Dictionary with calibrated probabilities and binary predictions
    """
    # Load image if it's a path
    if isinstance(img, (str, pathlib.Path)):
        img_array = skio.imread(str(img))
    else:
        img_array = np.asarray(img)
    
    with torch.no_grad():
        # Get raw model outputs
        tensor = _prepare(img_array).unsqueeze(0).to(DEVICE)  # Add batch dimension
        logits = _load_model()(tensor)[0]  # (18,)
        
        # Apply calibration (convert logits to probabilities first)
        probabilities = torch.sigmoid(logits.unsqueeze(0))  # Convert logits to probabilities
        calibration_results = _calibration.calibrate_probabilities(
            probabilities, apply_op_norm=apply_op_norm
        )
        
        # Extract results for single image
        calibrated_probs = calibration_results['probabilities'][0].cpu().numpy()
        if threshold_type == "op":
            binary_preds = calibration_results['op_predictions'][0].cpu().numpy()
        else:
            binary_preds = calibration_results['ppv80_predictions'][0].cpu().numpy()
    
    # Debug: print calibrated results
    print(f"DEBUG: Calibrated results (op_norm={apply_op_norm}, threshold={threshold_type})")
    for cls, prob, pred in zip(PATHOLOGIES, calibrated_probs, binary_preds):
        pred_str = "1" if pred == 1.0 else "0" if pred == 0.0 else "N/A"
        print(f"{cls:20} | prob: {prob:.4f} | pred: {pred_str}")
    
    # Return results
    result = {}
    for cls, prob, pred in zip(PATHOLOGIES, calibrated_probs, binary_preds):
        result[f"{cls}_probability"] = float(prob)
        if not np.isnan(pred):
            result[f"{cls}_prediction"] = int(pred)
        else:
            result[f"{cls}_prediction"] = None
    
    return result

def classify_logits(img: NP_OR_PATH) -> Dict[str, float]:
    """Return raw logits instead of probabilities."""
    # prepare on CPU to avoid host-to-device bottleneck
    if isinstance(img, (str, pathlib.Path)):
        img = skio.imread(str(img))
    tensor = _prepare(np.asarray(img))
    batch = tensor.unsqueeze(0).to(DEVICE, non_blocking=True)  # (1,C,224,224)

    with torch.no_grad():
        logits = _load_model()(batch)                           # (1,18)
        logits_np = logits.cpu().numpy().squeeze()              # (18,)

    return {cls: float(logit) for cls, logit in zip(PATHOLOGIES, logits_np)}

def classify_and_threshold(img: NP_OR_PATH, threshold: float = 0.5):
    """
    Classify image and return both probabilities and binary labels based on threshold.
    
    Returns:
        tuple: (probabilities_dict, labels_dict)
    """
    probs = classify_image(img)
    labels = {cls: 1 if prob > threshold else 0 for cls, prob in probs.items()}
    return probs, labels


def preprocess_cxr(img: np.ndarray) -> torch.Tensor:
    """
    Preprocess CXR image for model input.

    This function is exported for backward compatibility.
    """
    # Debug: print image stats before preprocessing
    print(f"preprocess_cxr: input img shape={img.shape}, dtype={img.dtype}, min={img.min()}, max={img.max()}, mean={img.mean()}")
    tensor = _prepare(img).unsqueeze(0)  # Add batch dimension
    # Debug: print tensor stats after preprocessing
    arr = tensor.numpy()
    print(f"preprocess_cxr: after _prepare shape={arr.shape}, min={arr.min()}, max={arr.max()}, mean={arr.mean()}")
    return tensor

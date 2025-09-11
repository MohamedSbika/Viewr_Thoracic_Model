# 🧠 AI Model Documentation

## Overview

This document provides detailed information about the AI models and implementations used in the Chest X-Ray Analysis API. The system leverages multiple deep learning models to provide comprehensive medical imaging analysis.

## 📁 Model Architecture

```
models/
├── classification.py      # Multi-label pathology classification
├── segmentation.py       # Anatomical region segmentation
├── gradcam.py           # Explainable AI visualizations
├── preprocessing.py     # Image preprocessing pipeline
├── report_generation.py # Automated medical reporting
├── calibration.py       # Model confidence calibration
└── __pycache__/         # Compiled Python modules
```

## 🔍 Core Model Components

### 1. Classification Model (`classification.py`)

**Purpose**: Multi-label pathology detection in chest X-rays

**Architecture**: 
- **Base Model**: TorchXRayVision DenseNet-121
- **Input Size**: 512x512 pixels (grayscale)
- **Output**: 18 pathology probability scores (0-1)

**Supported Pathologies**:
```python
PATHOLOGIES = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Effusion', 'Emphysema', 'Fibrosis', 'Fracture',
    'Hernia', 'Infiltration', 'Mass', 'Nodule',
    'Pleural_Thickening', 'Pneumonia', 'Pneumothorax',
    'Support Devices', 'Lung Lesion', 'Lung Opacity'
]
```

**Key Features**:
- Pre-trained on large-scale chest X-ray datasets
- Multi-label sigmoid activation for independent pathology prediction
- Uncertainty quantification through calibration
- DICOM and standard image format support

### 2. Segmentation Model (`segmentation.py`)

**Purpose**: Anatomical region identification and segmentation

**Architecture**:
- **Base Model**: PSPNet (Pyramid Scene Parsing Network)
- **Backbone**: ResNet-based encoder
- **Input Size**: 512x512 pixels
- **Output**: Pixel-wise segmentation masks

**Segmentation Classes**:
- **Left Clavicle**
- **Right Clavicle**
- **Left Scapula**
- **Right Scapula**
- **Left Lung**
- **Right Lung**
- **Left Hilus Pulmonis**
- **Right Hilus Pulmonis**
- **Heart**
- **Aorta**
- **Facies Diaphragmatica**
- **Mediastinum**
- **Weasand**
- **Spine**

**Applications**:
- Region-of-interest (ROI) analysis
- Anatomical landmark detection
- Pathology localization constraints
- Quality assessment for proper positioning

### 3. GradCAM Visualization (`gradcam.py`)

**Purpose**: Explainable AI through activation heatmaps

**Methodology**:
- **Gradient-weighted Class Activation Mapping**
- Layer-wise feature importance visualization
- Pathology-specific attention maps

**Technical Details**:
```python
# GradCAM computation flow
1. Forward pass → Feature maps + Predictions
2. Backward pass → Gradients for target class
3. Global average pooling → Channel weights
4. Weighted combination → Activation heatmap
5. ReLU + Normalization → Final visualization
```

**Output Formats**:
- Raw heatmaps (numpy arrays)
- Overlay visualizations (RGB images)
- Interactive plotting capabilities (optional)

### 4. Preprocessing Pipeline (`preprocessing.py`)

**Purpose**: Standardized image preparation for model inference

**Main Function**: `preprocess_cxr()`

**Architecture**:
- **TorchXRayVision Integration**: Uses official XRV normalization and transforms
- **Input Flexibility**: Supports numpy arrays and PyTorch tensors
- **Output**: Standardized tensors ready for model inference

**Preprocessing Steps**:
1. **Input Conversion**: PyTorch tensor → numpy array conversion
2. **RGB → Grayscale**: Weighted conversion (0.299×R + 0.587×G + 0.114×B)
3. **Data Type**: Convert to float32 while preserving 0-255 range
4. **TorchXRayVision Normalization**: Scales to [-1024, +1024] range (HU-style)
5. **Channel Addition**: Add channel dimension → (1, H, W)
6. **Center Crop & Resize**: XRV transforms to 224×224 pixels
7. **Tensor Output**: Final shape (1, 224, 224) for model input

**Key Features**:
```python
def preprocess_cxr(
    image: Union[np.ndarray, torch.Tensor],
    return_original_size: bool = False,
) -> torch.Tensor:
    """
    Pre-process chest X-ray for TorchXRayVision DenseNet-121
    
    Parameters:
    - image: 2D (H,W) or 3D (H,W,3) image in uint8/float32
    - return_original_size: Skip crop/resize, return (1,H,W)
    
    Returns:
    - torch.Tensor: Preprocessed image tensor
    """
```

**Normalization Details**:
- **TorchXRayVision Standard**: Uses `xrv.datasets.normalize(image, 255)`
- **HU-style Scaling**: Converts pixel values to Hounsfield Unit-like range
- **Model Compatibility**: Matches training data preprocessing exactly

**Transform Pipeline**:
```python
# TorchXRayVision transforms for consistent preprocessing
transform = torchvision.transforms.Compose([
    xrv.datasets.XRayCenterCrop(),    # Center crop to square
    xrv.datasets.XRayResizer(224)     # Resize to 224x224
])
```

**Supported Input Formats**:
- **Grayscale**: (H, W) arrays
- **RGB**: (H, W, 3) arrays with automatic conversion
- **Single Channel**: (H, W, 1) arrays
- **PyTorch Tensors**: Automatic CPU conversion
- **NumPy Arrays**: Direct processing

**Output Specifications**:
- **Standard Mode**: (1, 224, 224) tensor for classification
- **Full Resolution Mode**: (1, H, W) tensor preserving original dimensions
- **Data Type**: torch.Tensor with float32 precision
- **Value Range**: [-1024, +1024] (HU-style normalization)

## 🚀 Usage Examples

### Preprocessing

```python
from models.preprocessing import preprocess_cxr
import numpy as np
import skimage.io as skio
import torch

# Load image
image = skio.imread("chest_xray.jpg")
print(f"Original shape: {image.shape}")  # e.g., (2048, 2048, 3)

# Standard preprocessing for classification
processed_tensor = preprocess_cxr(image)
print(f"Processed shape: {processed_tensor.shape}")  # (1, 224, 224)
print(f"Value range: [{processed_tensor.min():.1f}, {processed_tensor.max():.1f}]")

# Full resolution preprocessing (for segmentation)
full_res_tensor = preprocess_cxr(image, return_original_size=True)
print(f"Full res shape: {full_res_tensor.shape}")  # (2048, 2048)

# Processing different input formats
# RGB image
rgb_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
processed_rgb = preprocess_cxr(rgb_image)

# Grayscale image
gray_image = np.random.randint(0, 255, (512, 512), dtype=np.uint8)
processed_gray = preprocess_cxr(gray_image)

# PyTorch tensor input
tensor_input = torch.randint(0, 255, (512, 512), dtype=torch.uint8)
processed_tensor = preprocess_cxr(tensor_input)

# Single channel image
single_channel = np.random.randint(0, 255, (512, 512, 1), dtype=np.uint8)
processed_single = preprocess_cxr(single_channel)

print("All preprocessing completed successfully!")
```

### Integration with Classification

```python
from models.preprocessing import preprocess_cxr
from models.classification import get_model, PATHOLOGIES
import torch

# Load model and image
model = get_model()
image = skio.imread("chest_xray.jpg")

# Preprocess for classification
processed_image = preprocess_cxr(image)

# Add batch dimension for model input
batch_input = processed_image.unsqueeze(0)  # (1, 1, 224, 224)

# Run inference
model.eval()
with torch.no_grad():
    logits = model(batch_input)
    probabilities = torch.sigmoid(logits)

# Convert to dictionary
results = {
    pathology: float(prob) 
    for pathology, prob in zip(PATHOLOGIES, probabilities[0])
}

print(f"Pneumothorax probability: {results['Pneumothorax']:.3f}")
```

### Integration with Segmentation

```python
from models.preprocessing import preprocess_cxr
from models.segmentation import segment_anatomy
import numpy as np

# Load image
image = skio.imread("chest_xray.jpg")

# For segmentation, we typically need full resolution
# Convert to grayscale first if needed
if len(image.shape) == 3:
    image = image.mean(axis=2).astype(np.uint8)

# The segmentation model has its own preprocessing
# but we can use preprocess_cxr for consistency
processed_image = preprocess_cxr(image, return_original_size=True)

# Convert back to numpy for segmentation
if isinstance(processed_image, torch.Tensor):
    processed_image = processed_image.numpy()

# Run segmentation
mask, probabilities, targets = segment_anatomy(processed_image)
print(f"Segmentation completed. Detected regions: {targets}")
```

### Preprocessing Validation

```python
from models.preprocessing import preprocess_cxr
import matplotlib.pyplot as plt

def validate_preprocessing(image_path: str):
    """Validate preprocessing pipeline with visualization"""
    
    # Load original image
    original = skio.imread(image_path)
    print(f"Original - Shape: {original.shape}, Range: [{original.min()}, {original.max()}]")
    
    # Standard preprocessing
    processed = preprocess_cxr(original)
    print(f"Processed - Shape: {processed.shape}, Range: [{processed.min():.1f}, {processed.max():.1f}]")
    
    # Full resolution preprocessing
    full_res = preprocess_cxr(original, return_original_size=True)
    print(f"Full res - Shape: {full_res.shape}, Range: [{full_res.min():.1f}, {full_res.max():.1f}]")
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    if len(original.shape) == 3:
        axes[0].imshow(original)
    else:
        axes[0].imshow(original, cmap='gray')
    axes[0].set_title(f"Original ({original.shape})")
    axes[0].axis('off')
    
    # Processed (224x224)
    axes[1].imshow(processed.squeeze(), cmap='gray')
    axes[1].set_title(f"Processed ({processed.shape})")
    axes[1].axis('off')
    
    # Full resolution
    axes[2].imshow(full_res.squeeze(), cmap='gray')
    axes[2].set_title(f"Full Resolution ({full_res.shape})")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return {
        'original': original,
        'processed': processed,
        'full_resolution': full_res
    }

# Usage
validation_results = validate_preprocessing("chest_xray.jpg")
```

### Classification

```python
from models.classification import classify_image, classify_batch, classify_image_calibrated

# Basic classification with raw probabilities
probabilities = classify_image("chest_xray.jpg")
print(f"Pneumonia probability: {probabilities['Pneumonia']:.3f}")

# Calibrated classification with binary predictions
calibrated_results = classify_image_calibrated(
    "chest_xray.jpg", 
    apply_op_norm=True, 
    threshold_type="ppv80"
)
print(f"Pneumonia probability: {calibrated_results['Pneumonia_probability']:.3f}")
print(f"Pneumonia prediction: {calibrated_results['Pneumonia_prediction']}")

# Batch processing
image_paths = ["image1.jpg", "image2.jpg", "image3.jpg"]
batch_results = classify_batch(image_paths, apply_op_norm=True)

# Get raw logits instead of probabilities
logits = classify_logits("chest_xray.jpg")
print(f"Pneumonia logit: {logits['Pneumonia']:.3f}")

# Classification with threshold
probs, labels = classify_and_threshold("chest_xray.jpg", threshold=0.5)
```

### Segmentation

```python
from models.segmentation import segment_anatomy

# Segment anatomical regions
import numpy as np
import skimage.io as skio

# Load image
image = skio.imread("chest_xray.jpg")
if len(image.shape) == 3:
    image = image.mean(axis=2)  # Convert to grayscale

# Perform segmentation
mask, probabilities, targets = segment_anatomy(image)

# Extract specific anatomical regions
left_lung_mask = (mask == 4)  # Left Lung
right_lung_mask = (mask == 5)  # Right Lung
heart_mask = (mask == 8)  # Heart

# Calculate region areas
left_lung_area = np.sum(left_lung_mask)
heart_area = np.sum(heart_mask)

print(f"Anatomical regions detected: {targets}")
print(f"Left lung area: {left_lung_area} pixels")
print(f"Heart area: {heart_area} pixels")
```

### GradCAM Visualization

```python
from models.gradcam import GradCAMWrapper, overlay_gradcam_with_mask, get_optimal_gradcam_config
from models.classification import get_model
import torch

# Get the classification model
model = get_model()

# Find the target layer for GradCAM
target_layer = None
for name, module in model.named_modules():
    if name == 'features.denseblock4':  # DenseNet-121 layer
        target_layer = module
        break

# Initialize GradCAM
gradcam = GradCAMWrapper(model, target_layer)

# Prepare image tensor (using classification preprocessing)
from models.classification import preprocess_cxr
image_tensor = preprocess_cxr(image)  # image is numpy array

# Generate heatmap for specific pathology
class_idx = 14  # Pneumothorax index in PATHOLOGIES list
heatmap = gradcam.generate_heatmap(image_tensor, class_idx=class_idx)

# Get optimal configuration for pathology
config = get_optimal_gradcam_config("Pneumothorax")
print(f"Optimal layer: {config['target_layer_name']}")
print(f"Anatomical classes: {config['allowed_classes']}")

# Create overlay with anatomical masking
overlay = overlay_gradcam_with_mask(
    original_gray=image,
    heatmap=heatmap,
    seg_mask=mask,  # from segmentation
    allowed_classes=config['allowed_classes'],
    percentile=config['percentile'],
    alpha=config['alpha']
)

# Enhanced overlay with contours and labels
from models.gradcam import overlay_gradcam_with_contours
enhanced_overlay = overlay_gradcam_with_contours(
    original_gray=image,
    heatmap=heatmap,
    seg_mask=mask,
    seg_targets=targets,
    allowed_classes=config['allowed_classes'],
    show_contours=True,
    show_labels=True,
    return_zone=True
)
overlay_with_zone, zone_annotation = enhanced_overlay
print(f"Activation zone: {zone_annotation}")
```

### Comprehensive Report Generation

```python
from models.report_generation import create_report_generator
import asyncio

# Create report generator
report_generator = create_report_generator()

# Prepare analysis results
classification_results = classify_image_calibrated("chest_xray.jpg")
segmentation_results = {
    'coverage_percent': {target: np.sum(mask == i) / mask.size * 100 
                        for i, target in enumerate(targets)},
    'masks': {target: (mask == i) for i, target in enumerate(targets)},
    'regions': {target: i for i, target in enumerate(targets)}
}
gradcam_results = {
    'activation_zones': {'Pneumothorax': {'max_activation': 0.85, 'activation_area': 15.2}},
    'statistics': {'Pneumothorax': {'max_activation': 0.85, 'mean_activation': 0.42}}
}

# Generate comprehensive report
async def generate_report():
    with open("chest_xray.jpg", "rb") as f:
        image_data = f.read()
    
    report = await report_generator.generate_comprehensive_report(
        image_data=image_data,
        classification_results=classification_results,
        segmentation_results=segmentation_results,
        gradcam_results=gradcam_results
    )
    
    print(f"Report success: {report.success}")
    print(f"Clinical impression: {report.clinical_impression}")
    print(f"Confidence score: {report.confidence_score:.1%}")
    
    return report

# Run report generation
report = asyncio.run(generate_report())
```

### Complete Pipeline Example

```python
import numpy as np
import skimage.io as skio
from models.classification import classify_image_calibrated
from models.segmentation import segment_anatomy
from models.gradcam import GradCAMWrapper, overlay_gradcam_with_contours, get_optimal_gradcam_config
from models.report_generation import create_report_generator
import asyncio

async def analyze_chest_xray(image_path: str):
    """Complete chest X-ray analysis pipeline"""
    
    # Load and preprocess image
    image = skio.imread(image_path)
    if len(image.shape) == 3:
        image = image.mean(axis=2)  # Convert to grayscale
    
    # 1. Classification
    classification_results = classify_image_calibrated(
        image_path, 
        apply_op_norm=True, 
        threshold_type="ppv80"
    )
    
    # 2. Segmentation
    mask, probabilities, targets = segment_anatomy(image)
    segmentation_results = {
        'coverage_percent': {target: np.sum(mask == i) / mask.size * 100 
                            for i, target in enumerate(targets)},
        'masks': {target: (mask == i) for i, target in enumerate(targets)},
        'regions': {target: i for i, target in enumerate(targets)}
    }
    
    # 3. GradCAM for significant findings
    from models.classification import get_model, PATHOLOGIES
    model = get_model()
    
    # Find significant pathologies (>50% probability)
    significant_pathologies = {
        path.replace('_probability', ''): prob 
        for path, prob in classification_results.items() 
        if path.endswith('_probability') and prob > 0.5
    }
    
    gradcam_results = {'activation_zones': {}, 'statistics': {}}
    
    for pathology in significant_pathologies:
        if pathology in PATHOLOGIES:
            class_idx = PATHOLOGIES.index(pathology)
            config = get_optimal_gradcam_config(pathology)
            
            # Get target layer
            target_layer = None
            for name, module in model.named_modules():
                if config['target_layer_name'] in name:
                    target_layer = module
                    break
            
            if target_layer:
                gradcam = GradCAMWrapper(model, target_layer)
                from models.classification import preprocess_cxr
                image_tensor = preprocess_cxr(image)
                heatmap = gradcam.generate_heatmap(image_tensor, class_idx=class_idx)
                
                # Store results
                gradcam_results['activation_zones'][pathology] = {
                    'max_activation': float(heatmap.max()),
                    'activation_area': float((heatmap > 0.5).sum() / heatmap.size * 100)
                }
                gradcam_results['statistics'][pathology] = {
                    'max_activation': float(heatmap.max()),
                    'mean_activation': float(heatmap.mean())
                }
    
    # 4. Generate comprehensive report
    report_generator = create_report_generator()
    with open(image_path, "rb") as f:
        image_data = f.read()
    
    report = await report_generator.generate_comprehensive_report(
        image_data=image_data,
        classification_results=classification_results,
        segmentation_results=segmentation_results,
        gradcam_results=gradcam_results
    )
    
    return {
        'classification': classification_results,
        'segmentation': segmentation_results,
        'gradcam': gradcam_results,
        'report': report
    }

# Usage
results = asyncio.run(analyze_chest_xray("chest_xray.jpg"))
print(f"Analysis complete. Report confidence: {results['report'].confidence_score:.1%}")
```

---

*Last updated: September 2025*
*Model version: v1.2.0*
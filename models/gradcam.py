from __future__ import annotations
import numpy as np
import torch
import cv2
from typing import List, Optional, Union, Tuple, Union, Tuple
from scipy.ndimage import gaussian_filter, center_of_mass
import skimage.measure

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# --------------------------------------------------------------------------- #
#  Grad-CAM Wrapper                                                           #
# --------------------------------------------------------------------------- #
class GradCAMWrapper:
    """
    Thin wrapper that keeps a GradCAM object alive and exposes
    generate_heatmap() → np.ndarray (H×W float 0-1).
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model.eval()
        self.cam = GradCAM(model=self.model, target_layers=[target_layer])

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        input_tensor : Tensor (1×C×H×W) pre-processed exactly as training.
        class_idx    : which logit to explain; None → use model’s top-1.

        Returns
        -------
        heatmap : H×W float in [0, 1]
        """
        targets = [ClassifierOutputTarget(class_idx)] if class_idx is not None else None

        grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets)
        heat = grayscale_cam[0]
        return np.clip(heat, 0.0, 1.0).astype(np.float32)

# --------------------------------------------------------------------------- #
#  Optional debug-only helper                                                 #
# --------------------------------------------------------------------------- #
def _apply_colormap(heat: np.ndarray) -> np.ndarray:
    """Return a BGR uint8 image for display."""
    heat_uint8 = np.clip(heat * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)

# --------------------------------------------------------------------------- #
#  Public utility: Grad-CAM overlay clipped to lung / heart masks             #
# --------------------------------------------------------------------------- #
def get_pathology_anatomy_mapping(pathology_name: str, precision_level: str = "primary") -> List[int]:
    """
    Get anatomically relevant segmentation classes for a specific pathology.
    
    Args:
        pathology_name: Name of the pathology
        precision_level: "primary" (most restrictive), "secondary" (balanced), "broad" (inclusive)
    
    Returns:
        List of anatomical class indices relevant to the pathology
    """
    pathology_lower = pathology_name.lower()
    
    # Anatomical class indices:
    # 0,1: Clavicles  2,3: Scapulae  4,5: Lungs  6,7: Hilus  8: Heart  9: Aorta
    # 10: Diaphragm  11: Mediastinum  12: Weasand  13: Spine
    
    # Lung Parenchymal Diseases
    if any(keyword in pathology_lower for keyword in ['atelectasis', 'consolidation', 'infiltration', 'pneumonia', 'emphysema', 'fibrosis', 'lung lesion', 'lung opacity']):
        if precision_level == "primary":
            return [4, 5]  # Lungs only
        elif precision_level == "secondary":
            return [4, 5, 6, 7]  # Lungs + Hilus
        else:  # broad
            return [4, 5, 6, 7, 10, 11]  # Lungs + Hilus + Diaphragm + Mediastinum
    
    # Pleural Diseases  
    elif any(keyword in pathology_lower for keyword in ['pneumothorax', 'effusion', 'pleural']):
        if precision_level == "primary":
            return [4, 5, 10]  # Lungs + Diaphragm
        elif precision_level == "secondary":
            return [4, 5, 8, 10]  # Lungs + Heart + Diaphragm
        else:  # broad
            return [4, 5, 8, 10, 11]  # Lungs + Heart + Diaphragm + Mediastinum
    
    # Cardiac/Mediastinal Diseases
    elif any(keyword in pathology_lower for keyword in ['cardiomegaly', 'cardiomediastinum', 'enlarged']):
        if precision_level == "primary":
            return [8, 11]  # Heart + Mediastinum
        elif precision_level == "secondary":
            return [8, 9, 11]  # Heart + Aorta + Mediastinum
        else:  # broad
            return [4, 5, 8, 9, 11]  # Include lungs for context
    
    # Pulmonary Edema (cardiac + pulmonary)
    elif 'edema' in pathology_lower:
        if precision_level == "primary":
            return [4, 5, 8]  # Lungs + Heart
        elif precision_level == "secondary":
            return [4, 5, 8, 10, 11]  # Lungs + Heart + Diaphragm + Mediastinum
        else:  # broad
            return [4, 5, 6, 7, 8, 10, 11]  # Full cardiopulmonary
    
    # Focal Masses/Nodules (location-dependent)
    elif any(keyword in pathology_lower for keyword in ['nodule', 'mass']):
        if precision_level == "primary":
            return [4, 5, 6, 7, 11]  # Lungs + Hilus + Mediastinum
        elif precision_level == "secondary":
            return [4, 5, 6, 7, 8, 11]  # Add heart
        else:  # broad
            return [4, 5, 6, 7, 8, 9, 10, 11]  # Comprehensive thoracic
    
    # Hernia
    elif 'hernia' in pathology_lower:
        if precision_level == "primary":
            return [10]  # Diaphragm only
        elif precision_level == "secondary":
            return [4, 5, 10]  # Diaphragm + Lungs
        else:  # broad
            return [4, 5, 8, 10, 11]  # Include cardiac structures
    
    # Fractures/Trauma
    elif 'fracture' in pathology_lower:
        # Special case: left clavicle fracture
        if 'left clavicle' in pathology_lower:
            return [0]  # Only left clavicle
        elif 'right clavicle' in pathology_lower:
            return [1]  # Only right clavicle
        elif precision_level == "primary":
            return [0, 1, 2, 3, 13]  # Bony structures only
        elif precision_level == "secondary":
            return [0, 1, 2, 3, 4, 5, 13]  # Add lungs for pneumothorax
        else:  # broad
            return [0, 1, 2, 3, 4, 5, 8, 10, 11, 13]  # Full trauma assessment
    
    # Default: Conservative lung focus
    else:
        if precision_level == "primary":
            return [4, 5]  # Lungs only
        elif precision_level == "secondary":
            return [4, 5, 8]  # Lungs + Heart
        else:  # broad
            return [4, 5, 8, 10, 11]  # Core thoracic structures

def get_optimal_gradcam_config(pathology_name: str) -> dict:
    """Get optimal Grad-CAM configuration based on pathology type and clinical knowledge."""
    pathology_lower = pathology_name.lower()
    
    # Get anatomically relevant regions using clinical mapping
    # Use "primary" precision for more focused targeting
    anatomical_classes = get_pathology_anatomy_mapping(pathology_name, "primary")
    
    # Configuration based on systematic testing results + clinical knowledge
    # Adjusted for better clinical interpretability and anatomical specificity
    if any(keyword in pathology_lower for keyword in ['pneumothorax', 'consolidation']):
        return {
            'target_layer_name': 'transition3',  # Better layer for focal pathologies
            'allowed_classes': anatomical_classes,
            'percentile': 75,  # Lower for broader, more interpretable coverage
            'alpha': 0.5  # More transparent
        }
    elif any(keyword in pathology_lower for keyword in ['effusion', 'atelectasis', 'pneumonia']):
        return {
            'target_layer_name': 'denseblock4',  # Good for diffuse pathologies
            'allowed_classes': anatomical_classes,
            'percentile': 70,  # Broader coverage for diffuse pathologies
            'alpha': 0.4  # More transparent
        }
    elif any(keyword in pathology_lower for keyword in ['cardiomegaly', 'cardiomediastinum', 'enlarged']):
        return {
            'target_layer_name': 'denseblock4',  # Heart/mediastinal structures
            'allowed_classes': anatomical_classes,
            'percentile': 65,  # Even broader for large cardiac structures
            'alpha': 0.4  # Much more transparent for cardiac
        }
    elif any(keyword in pathology_lower for keyword in ['edema']):
        return {
            'target_layer_name': 'denseblock4',  # Multi-system pathology
            'allowed_classes': anatomical_classes,
            'percentile': 70,  # Balanced coverage
            'alpha': 0.4  # More transparent
        }
    elif any(keyword in pathology_lower for keyword in ['nodule', 'mass', 'lesion']):
        return {
            'target_layer_name': 'transition3',  # Sharp focus for discrete lesions
            'allowed_classes': anatomical_classes,
            'percentile': 80,  # More focused for discrete lesions
            'alpha': 0.6  # Higher contrast for small lesions
        }
    elif any(keyword in pathology_lower for keyword in ['fracture']):
        # Special case: left clavicle fracture
        if 'left clavicle' in pathology_lower:
            return {
                'target_layer_name': 'transition3',
                'allowed_classes': [0],  # Only left clavicle
                'percentile': 80,  # Sharper focus
                'alpha': 0.6  # Higher contrast for small bone
            }
        elif 'right clavicle' in pathology_lower:
            return {
                'target_layer_name': 'transition3',
                'allowed_classes': [1],  # Only right clavicle
                'percentile': 80,
                'alpha': 0.6
            }
        else:
            return {
                'target_layer_name': 'transition3',  # Bone structures
                'allowed_classes': anatomical_classes,
                'percentile': 75,  # Sharp focus
                'alpha': 0.5  # Moderate transparency
            }
    else:
        # Default configuration - conservative lung focus
        return {
            'target_layer_name': 'transition3',
            'allowed_classes': get_pathology_anatomy_mapping(pathology_name, "primary"),
            'percentile': 75,  # More interpretable default
            'alpha': 0.4  # More transparent default
        }

def overlay_gradcam_with_mask(
    original_gray: np.ndarray,
    heatmap: np.ndarray,
    seg_mask: np.ndarray,
    allowed_classes: List[int] = [4, 5, 8, 10, 11],
    percentile: int = 95,
    alpha: float = 0.40,
    return_zone: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, str]]:
    """
    Blend Grad-CAM with image **only where seg_mask ∈ allowed_classes**.

    Returns RGB uint8 overlay (H×W×3).
    """
    # Ensure original image is in [0,1] float32 grayscale
    if original_gray.ndim == 3:
        # If it's already RGB, convert to grayscale first
        original_gray = np.mean(original_gray, axis=2)
    
    if original_gray.dtype != np.float32:
        if original_gray.max() > 1:
            original_gray = original_gray.astype(np.float32) / 255.0
        else:
            original_gray = original_gray.astype(np.float32)
    
    # Apply mask to heatmap - only show activations in anatomically relevant regions
    keep = np.isin(seg_mask, allowed_classes)
    masked_heat = np.where(keep, heatmap, 0.0)

    # Enhanced preprocessing for better clinical visualization
    if keep.any():
        # Use lower percentile for broader, more interpretable activations
        thr = np.percentile(masked_heat[keep], max(percentile - 15, 70))
        masked_heat = np.where(masked_heat >= thr, masked_heat, 0.0)
        
        # Apply Gaussian smoothing for better clinical interpretation
        masked_heat = gaussian_filter(masked_heat, sigma=1.0)  # Reduced sigma for sharper focus
        
        # Enhance contrast using power law transformation
        masked_heat = np.power(masked_heat, 0.8)  # Less aggressive transformation
        
        # Normalize to full range for better visibility
        if masked_heat.max() > 0:
            masked_heat = masked_heat / masked_heat.max()
        
        # Additional anatomical filtering - zero out weak activations outside primary anatomy
        # This ensures only strong, anatomically relevant activations are shown
        anatomical_mask = np.isin(seg_mask, allowed_classes)
        masked_heat = masked_heat * anatomical_mask

    # Create clinical-grade colormap (similar to medical imaging standards)
    # Use jet-like colormap: blue -> cyan -> green -> yellow -> red
    colormap = np.zeros_like(np.stack([original_gray, original_gray, original_gray], axis=-1))
    
    # Create smooth color transitions
    # Blue to cyan to green to yellow to red progression
    heat_normalized = masked_heat
    
    try:
        # Red channel: increases from 0.5 to 1.0
        colormap[:, :, 0] = np.where(heat_normalized > 0.5, 
                                    heat_normalized, 
                                    heat_normalized * 0.5)
        
        # Green channel: bell curve peaking at 0.5
        colormap[:, :, 1] = np.where(heat_normalized <= 0.5,
                                    heat_normalized * 2,  # 0 to 1 in first half
                                    2 - heat_normalized * 2)  # 1 to 0 in second half
        
        # Blue channel: decreases from 1.0 to 0
        colormap[:, :, 2] = np.where(heat_normalized > 0,
                                    np.maximum(0, 1.0 - heat_normalized * 2),
                                    0)
    except Exception as colormap_error:
        print(f"Colormap creation error: {colormap_error}")
        # Fallback to simple red-yellow colormap
        colormap[:, :, 0] = heat_normalized  # Red channel
        colormap[:, :, 1] = heat_normalized * 0.7  # Green channel (for orange/yellow)
        colormap[:, :, 2] = 0  # No blue
    
    # Convert grayscale to RGB base with slight enhancement for better contrast
    gray_enhanced = np.power(original_gray, 0.9)  # Slight gamma correction
    gray_rgb = np.stack([gray_enhanced, gray_enhanced, gray_enhanced], axis=-1)
    
    # Enhanced blending with adaptive alpha based on activation strength
    try:
        # More conservative adaptive alpha - only strong activations get higher opacity
        adaptive_alpha = alpha * (0.1 + 0.6 * heat_normalized)  # Much more transparent for weak activations
        # Ensure we don't exceed the base alpha value
        adaptive_alpha = np.minimum(adaptive_alpha, alpha)
        
        # Expand alpha to match RGB dimensions (H, W, 3)
        adaptive_alpha_rgb = np.stack([adaptive_alpha, adaptive_alpha, adaptive_alpha], axis=-1)
        
        overlay_rgb = (1.0 - adaptive_alpha_rgb) * gray_rgb + adaptive_alpha_rgb * colormap
    except Exception as blending_error:
        print(f"Blending error: {blending_error}")
        # Fallback to simple blending with reduced alpha
        reduced_alpha = alpha * 0.7  # Make it more transparent
        
        # Expand alpha for RGB dimensions in fallback too
        reduced_alpha_rgb = np.full_like(gray_rgb, reduced_alpha)
        
        overlay_rgb = (1.0 - reduced_alpha_rgb) * gray_rgb + reduced_alpha_rgb * colormap
        
    overlay_rgb = np.clip(overlay_rgb, 0.0, 1.0)
    
    zone_annotation = "unknown"

    if return_zone:
        # Compute center of mass of activation
        com = center_of_mass(masked_heat)
        if com is not None and not np.isnan(com[0]):
            row, col = int(com[0]), int(com[1])
            h, w = seg_mask.shape
            if row < h / 3:
                vert = "upper"
            elif row < 2 * h / 3:
                vert = "mid"
            else:
                vert = "lower"

            if col < w / 2:
                horiz = "Left Lung"
            else:
                horiz = "Right Lung"

            zone_annotation = f"{horiz} – {vert} zone"

    return (overlay_rgb, zone_annotation) if return_zone else overlay_rgb

def overlay_gradcam_with_contours(
    original_gray: np.ndarray,
    heatmap: np.ndarray,
    seg_mask: np.ndarray,
    seg_targets: List[str],
    allowed_classes: List[int] = [4, 5, 8, 10, 11],
    percentile: int = 95,
    alpha: float = 0.40,
    return_zone: bool = False,
    show_contours: bool = True,
    show_labels: bool = True
) -> Union[np.ndarray, Tuple[np.ndarray, str]]:
    """
    Enhanced Grad-CAM overlay with anatomical contours and labels for better clinical interpretation.
    
    This function combines the Grad-CAM heatmap with anatomical contours and labels to show:
    1. Model activation patterns (colormap)
    2. Anatomical boundaries (contour lines)
    3. Anatomical labels with arrows (text annotations)
    4. Pathology-specific focus regions
    """
    # Generate base overlay without contours
    base_overlay = overlay_gradcam_with_mask(
        original_gray=original_gray,
        heatmap=heatmap,
        seg_mask=seg_mask,
        allowed_classes=allowed_classes,
        percentile=percentile,
        alpha=alpha,
        return_zone=return_zone
    )
    
    # Handle return_zone case
    if return_zone:
        overlay_rgb, zone_annotation = base_overlay
    else:
        overlay_rgb = base_overlay
        zone_annotation = "unknown"
    
    # Add anatomical contours if requested
    if show_contours:
        overlay_rgb = add_anatomical_contours(
            overlay_rgb=overlay_rgb,
            seg_mask=seg_mask,
            seg_targets=seg_targets,
            allowed_classes=allowed_classes,
            line_width=2
        )
    
    # Add anatomical labels with arrows if requested
    if show_labels:
        overlay_rgb = add_anatomical_labels(
            overlay_rgb=overlay_rgb,
            seg_mask=seg_mask,
            seg_targets=seg_targets,
            allowed_classes=allowed_classes,
            font_scale=0.6,
            font_thickness=2
        )

    return (overlay_rgb, zone_annotation) if return_zone else overlay_rgb

def add_anatomical_contours(
    overlay_rgb: np.ndarray,
    seg_mask: np.ndarray,
    seg_targets: List[str],
    allowed_classes: List[int],
    line_width: int = 2
) -> np.ndarray:
    """
    Add anatomical contours to the Grad-CAM overlay for better clinical interpretation.
    
    Args:
        overlay_rgb: RGB overlay image [0,1] float
        seg_mask: Segmentation mask with class indices
        seg_targets: List of anatomical region names
        allowed_classes: List of anatomical class indices to show contours for
        line_width: Thickness of contour lines
    
    Returns:
        RGB overlay with anatomical contours added
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.path import Path
    import skimage.measure
    
    # Convert to uint8 for processing
    overlay_uint8 = (overlay_rgb * 255).astype(np.uint8)
    
    # Define colors for different anatomical regions
    region_colors = {
        4: (255, 0, 0),      # Left Lung - Red
        5: (0, 0, 255),      # Right Lung - Blue  
        8: (0, 255, 0),      # Heart - Green
        6: (255, 255, 0),    # Left Hilus - Yellow
        7: (255, 0, 255),    # Right Hilus - Magenta
        9: (0, 255, 255),    # Aorta - Cyan
        10: (255, 165, 0),   # Diaphragm - Orange
        11: (128, 0, 128),   # Mediastinum - Purple
    }
    
    try:
        # Add contours for each relevant anatomical region
        for class_idx in allowed_classes:
            if class_idx < len(seg_targets):
                # Create binary mask for this anatomical region
                binary_mask = (seg_mask == class_idx).astype(np.uint8)
                
                if binary_mask.sum() > 0:  # Only if region exists
                    # Find contours
                    contours = skimage.measure.find_contours(binary_mask, 0.5)
                    
                    # Get color for this region
                    color = region_colors.get(class_idx, (255, 255, 255))  # Default white
                    
                    # Draw contours on the overlay
                    for contour in contours:
                        # Convert contour coordinates to integer
                        contour = contour.astype(int)
                        
                        # Draw contour lines
                        for i in range(len(contour) - 1):
                            y1, x1 = contour[i]
                            y2, x2 = contour[i + 1]
                            
                            # Ensure coordinates are within image bounds
                            if (0 <= y1 < overlay_uint8.shape[0] and 0 <= x1 < overlay_uint8.shape[1] and
                                0 <= y2 < overlay_uint8.shape[0] and 0 <= x2 < overlay_uint8.shape[1]):
                                
                                # Draw line with specified thickness
                                import cv2
                                cv2.line(overlay_uint8, (x1, y1), (x2, y2), color, line_width)
                    
    except Exception as contour_error:
        print(f"Error adding anatomical contours: {contour_error}")
        # Return original overlay if contour generation fails
        pass
    
    # Convert back to float [0,1]
    return overlay_uint8.astype(np.float32) / 255.0

def add_anatomical_labels(
    overlay_rgb: np.ndarray,
    seg_mask: np.ndarray,
    seg_targets: List[str],
    allowed_classes: List[int],
    font_scale: float = 0.6,
    font_thickness: int = 2
) -> np.ndarray:
    """
    Add anatomical labels with arrows pointing to relevant structure borders.
    
    Args:
        overlay_rgb: RGB overlay image [0,1] float
        seg_mask: Segmentation mask with class indices
        seg_targets: List of anatomical region names
        allowed_classes: List of anatomical class indices to label
        font_scale: Size of the text labels
        font_thickness: Thickness of the text
    
    Returns:
        RGB overlay with anatomical labels and arrows added
    """
    import cv2
    from scipy.ndimage import center_of_mass
    
    # Convert to uint8 for OpenCV operations
    overlay_uint8 = (overlay_rgb * 255).astype(np.uint8)
    h, w = overlay_uint8.shape[:2]
    
    # Define colors for different anatomical regions (matching contours)
    region_colors = {
        4: (255, 0, 0),      # Left Lung - Red
        5: (0, 0, 255),      # Right Lung - Blue  
        8: (0, 255, 0),      # Heart - Green
        6: (255, 255, 0),    # Left Hilus - Yellow
        7: (255, 0, 255),    # Right Hilus - Magenta
        9: (0, 255, 255),    # Aorta - Cyan
        10: (255, 165, 0),   # Diaphragm - Orange
        11: (128, 0, 128),   # Mediastinum - Purple
    }
    
    # Clean anatomical names for display
    def clean_name(name: str) -> str:
        """Clean up anatomical names for better display."""
        name = name.replace('_', ' ').title()
        # Handle specific medical terms
        replacements = {
            'Facies Diaphragmatica': 'Diaphragm',
            'Left Lung': 'L. Lung',
            'Right Lung': 'R. Lung',
            'Left Hilus': 'L. Hilus', 
            'Right Hilus': 'R. Hilus',
            'Cardiomediastinum': 'Mediastinum'
        }
        for old, new in replacements.items():
            if old.lower() in name.lower():
                return new
        return name
    
    def find_nearest_border_point(binary_mask: np.ndarray, label_x: int, label_y: int) -> tuple:
        """Find the nearest border point of the anatomical structure to the label position."""
        # Find contours of the binary mask
        contours = skimage.measure.find_contours(binary_mask, 0.5)
        
        if not contours:
            # Fallback to center of mass if no contours found
            com = center_of_mass(binary_mask)
            return (int(com[1]), int(com[0])) if com is not None else (label_x, label_y)
        
        # Find the contour point closest to the label position
        min_distance = float('inf')
        nearest_point = (label_x, label_y)
        
        for contour in contours:
            for point in contour:
                y, x = int(point[0]), int(point[1])
                distance = ((x - label_x) ** 2 + (y - label_y) ** 2) ** 0.5
                if distance < min_distance:
                    min_distance = distance
                    nearest_point = (x, y)
        
        return nearest_point
    
    try:
        # Process each anatomical region
        for class_idx in allowed_classes:
            if class_idx < len(seg_targets):
                # Create binary mask for this anatomical region
                binary_mask = (seg_mask == class_idx).astype(np.uint8)
                
                if binary_mask.sum() > 100:  # Only label significant regions
                    # Find center of mass for initial positioning reference
                    com = center_of_mass(binary_mask)
                    
                    if com is not None and not np.isnan(com[0]):
                        center_y, center_x = int(com[0]), int(com[1])
                        
                        # Get anatomical name and color
                        region_name = clean_name(seg_targets[class_idx])
                        color = region_colors.get(class_idx, (255, 255, 255))
                        
                        # Special positioning for specific anatomical structures
                        if 'diaphragm' in region_name.lower():
                            # Place diaphragm label at bottom left
                            label_x, label_y = 20, h - 40
                        else:
                            # Calculate optimal label position for other structures
                            # Determine the best quadrant based on structure position
                            if center_x < w // 2:  # Left side structures
                                if center_y < h // 2:  # Upper left
                                    label_x, label_y = max(10, center_x - 120), max(30, center_y - 40)
                                else:  # Lower left
                                    label_x, label_y = max(10, center_x - 120), min(h - 30, center_y + 40)
                            else:  # Right side structures
                                if center_y < h // 2:  # Upper right
                                    label_x, label_y = min(w - 100, center_x + 60), max(30, center_y - 40)
                                else:  # Lower right
                                    label_x, label_y = min(w - 100, center_x + 60), min(h - 30, center_y + 40)
                        
                        # Ensure label position is within bounds
                        label_x = max(10, min(label_x, w - 100))
                        label_y = max(30, min(label_y, h - 10))
                        
                        # Find the nearest border point instead of pointing to center
                        border_x, border_y = find_nearest_border_point(binary_mask, label_x, label_y)
                        
                        # Draw arrow from label to border point
                        arrow_start = (label_x, label_y)
                        arrow_end = (border_x, border_y)
                        
                        # Only draw arrow if it's a reasonable distance
                        arrow_distance = ((border_x - label_x) ** 2 + (border_y - label_y) ** 2) ** 0.5
                        if 20 < arrow_distance < 200:  # Reasonable arrow length
                            # Draw arrow line
                            cv2.arrowedLine(overlay_uint8, arrow_start, arrow_end, 
                                          color, thickness=2, tipLength=0.3)
                        
                        # Add text background for better readability
                        text_size = cv2.getTextSize(region_name, cv2.FONT_HERSHEY_SIMPLEX, 
                                                  font_scale, font_thickness)[0]
                        
                        # Background rectangle
                        bg_start = (label_x - 5, label_y - text_size[1] - 5)
                        bg_end = (label_x + text_size[0] + 5, label_y + 5)
                        cv2.rectangle(overlay_uint8, bg_start, bg_end, (0, 0, 0), -1)
                        cv2.rectangle(overlay_uint8, bg_start, bg_end, color, 1)
                        
                        # Draw text label
                        cv2.putText(overlay_uint8, region_name, (label_x, label_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness)
                        
    except Exception as label_error:
        print(f"Error adding anatomical labels: {label_error}")
        # Return original overlay if labeling fails
        pass
    
    # Convert back to float [0,1]
    return overlay_uint8.astype(np.float32) / 255.0

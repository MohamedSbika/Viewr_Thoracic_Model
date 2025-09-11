import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from PIL import Image

import cv2
from scipy.interpolate import splprep, splev

# Added imports for GradCAM integration
from models.segmentation import segment_anatomy
from models.classification import get_model
from models.preprocessing import preprocess_cxr
from models.gradcam import GradCAMWrapper

def test_segmentation_on_image(img_path="img.jpg"):
    # Load raw image as uint8 grayscale
    pil_img = Image.open(img_path).convert("L")
    img_np = np.array(pil_img).astype(np.uint8)

    print(f"Image shape: {img_np.shape}, min: {img_np.min()}, max: {img_np.max()}")

    # Run segmentation pipeline
    mask, mask_probs, targets = segment_anatomy(img_np)

    print(f"Mask shape: {mask.shape}, unique labels: {np.unique(mask)}")
    print(f"Probability maps shape: {mask_probs.shape}, targets: {targets}")
    # print mask_probs so I can view the masks later
    for i, target in enumerate(targets):
        print(f"Target {i}: {target}, unique values in mask_probs: {np.unique(mask_probs[i])}")
    
    
    # # Define display setup
    # num_maps = 3
    # single_width = 6
    # single_height = 5
    # figsize = (single_width * (num_maps + 1), single_height)
    # plt.figure(figsize=figsize)

    # # Show original image
    resized_img = pil_img.resize(mask_probs[0].shape[::-1], Image.BILINEAR)
    # plt.subplot(1, num_maps + 1, 1)
    # plt.imshow(resized_img, cmap="gray")
    # plt.title("Original Image")
    # plt.axis("off")

    # # Show binary masks for Left Lung (4), Right Lung (5), Heart (8)
    # for idx, i in enumerate([4, 5, 8]):
    #     plt.subplot(1, num_maps + 1, idx + 2)
    #     # Convert probability maps to clean binary masks
    #     binary_mask = (mask_probs[i] > 0.5).astype(np.uint8)
    #     plt.imshow(binary_mask, cmap="plasma", vmin=0, vmax=1)
    #     plt.title(targets[i])
    #     plt.axis("off")

    # plt.tight_layout()
    # plt.subplots_adjust(hspace=1, wspace=0.2)
    # plt.suptitle("Segmentation Binary Masks", fontsize=16)
    # #plt.savefig("segmentation_results.png", bbox_inches='tight', dpi=300)
    # plt.show()
    
    # Overlay clean segmentation contours on the original image with translucent overlays (Figure 1)
    fig1 = plt.figure(num=1, figsize=(10, 10))
    plt.imshow(resized_img, cmap="gray", alpha=1.0)  # Original image
    
    colors = ['red', 'blue', 'green']  # Colors for Left Lung, Right Lung, Heart
    color_rgba = [(1, 0, 0, 1), (0, 0, 1, 1), (0, 1, 0, 1)]  # Full intensity RGB colors (alpha managed separately)
    
    for idx, i in enumerate([4, 5, 8]):
        # Create clean binary mask with threshold
        binary_mask = (mask_probs[i] > 0.5).astype(np.uint8)

        # Smooth the mask with morphological closing and Gaussian blur
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        blurred_mask = cv2.GaussianBlur(closed_mask, (21, 21), 0)
        
        # Add translucent overlay - with higher opacity and proper color mapping
        mask_rgb = np.zeros((blurred_mask.shape[0], blurred_mask.shape[1], 4), dtype=np.float32)
        mask_rgb[..., 0] = color_rgba[idx][0] * blurred_mask  # R
        mask_rgb[..., 1] = color_rgba[idx][1] * blurred_mask  # G
        mask_rgb[..., 2] = color_rgba[idx][2] * blurred_mask  # B
        mask_rgb[..., 3] = 0.1 * blurred_mask  # Alpha (increased from 0.2 to 0.4)
        plt.imshow(mask_rgb)

        # Find contours using OpenCV for cleaner results
        contours, _ = cv2.findContours((blurred_mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        # Draw only the outer contours, with smoothing
        for contour in contours:
            if cv2.contourArea(contour) > 100:
                contour = contour.squeeze()
                if len(contour.shape) == 2 and len(contour) > 7:
                    try:
                        x, y = contour[:, 0], contour[:, 1]
                        tck, u = splprep([x, y], s=5.0, per=True)
                        unew = np.linspace(0, 1.0, 200)
                        out = splev(unew, tck)
                        plt.plot(out[0], out[1], color=colors[idx], linewidth=2, alpha=0.8)
                    except Exception:
                        epsilon = 0.003 * cv2.arcLength(contour, True)
                        smooth_contour = cv2.approxPolyDP(contour, epsilon, True)
                        contour_points = smooth_contour.squeeze()
                        if len(contour_points.shape) == 2 and len(contour_points) > 3:
                            plt.plot(contour_points[:, 0], contour_points[:, 1], color=colors[idx], linewidth=2, alpha=0.8)
    
    # Add legend with semi-transparent patches to match the visualization
    legend_elements = [
        Patch(facecolor=(1, 0, 0, 0.4), edgecolor=colors[0], label='Left Lung'),
        Patch(facecolor=(0, 0, 1, 0.4), edgecolor=colors[1], label='Right Lung'),
        Patch(facecolor=(0, 1, 0, 0.4), edgecolor=colors[2], label='Heart')
    ]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    plt.title("Original Image with Translucent Overlays and Clean Segmentation Contours")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("segmentation_overlay.png", bbox_inches='tight', dpi=300)

    # # Additional comparison: Probability vs Binary masks
    # plt.figure(figsize=(18, 6))
    
    # # Original image
    # plt.subplot(2, 4, 1)
    # plt.imshow(resized_img, cmap="gray")
    # plt.title("Original Image")
    # plt.axis("off")
    
    # # Show comparison for each anatomical region
    # region_names = ["Left Lung", "Right Lung", "Heart"]
    # region_indices = [4, 5, 8]
    
    # for idx, (region_name, i) in enumerate(zip(region_names, region_indices)):
    #     # Probability heatmap (original blurry version)
    #     plt.subplot(2, 4, idx + 2)
    #     plt.imshow(mask_probs[i], cmap="viridis", vmin=0, vmax=1)
    #     plt.title(f"{region_name}\n(Probability Heatmap)")
    #     plt.axis("off")
        
    #     # Binary mask (cleaned version)
    #     plt.subplot(2, 4, idx + 5)
    #     binary_mask = (mask_probs[i] > 0.5).astype(np.uint8)
    #     plt.imshow(binary_mask, cmap="plasma", vmin=0, vmax=1)
    #     plt.title(f"{region_name}\n(Binary Mask)")
    #     plt.axis("off")
    
    # plt.suptitle("Comparison: Probability Heatmaps vs Binary Masks", fontsize=16)
    # plt.tight_layout()
    # plt.show()
    
    # Create a comprehensive 14-subplot figure showing all anatomical targets (Figure 2)
    fig2 = plt.figure(num=2, figsize=(20, 15))
    
    # Define a colormap with 14 distinct colors for the different anatomical structures
    target_colors = [
        'red', 'darkred', 'blue', 'darkblue', 'green', 'darkgreen',
        'orange', 'darkorange', 'purple', 'darkviolet', 
        'cyan', 'darkcyan', 'gold', 'brown'
    ]
    
    # Create 4x4 grid (16 subplots with 14 used, first one for the original image)
    plt.subplot(4, 4, 1)
    plt.imshow(resized_img, cmap="gray")
    plt.title("Original Image", fontsize=10)
    plt.axis("off")
    
    # For each target, create a subplot with the original image, translucent overlay and contour
    for i, target in enumerate(targets):
        plt.subplot(4, 4, i + 2)  # +2 because we started with 1 and want to skip the first subplot
        
        # Show the original image as background
        plt.imshow(resized_img, cmap="gray")
        
        # Only process if there's a reasonable prediction
        if mask_probs[i].max() > 0.1:  # Lower threshold to capture more structures
            # Create clean binary mask with threshold
            binary_mask = (mask_probs[i] > 0.3).astype(np.uint8)  # Slightly lower threshold
            
            # Smooth the mask with morphological operations and Gaussian blur
            kernel_size = max(5, int(15 * binary_mask.sum() / (512*512)))  # Adaptive kernel size
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            closed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
            blurred_mask = cv2.GaussianBlur(closed_mask, (21, 21), 0)
            
            # Add translucent overlay
            mask_rgb = np.zeros((blurred_mask.shape[0], blurred_mask.shape[1], 4), dtype=np.float32)
            # Use RGB components from target_colors
            color = target_colors[i]
            if color == 'red':
                rgb = (1, 0, 0)
            elif color == 'darkred':
                rgb = (0.5, 0, 0)
            elif color == 'blue':
                rgb = (0, 0, 1)
            elif color == 'darkblue':
                rgb = (0, 0, 0.5)
            elif color == 'green':
                rgb = (0, 1, 0)
            elif color == 'darkgreen':
                rgb = (0, 0.5, 0)
            elif color == 'orange':
                rgb = (1, 0.65, 0)
            elif color == 'darkorange':
                rgb = (1, 0.55, 0)
            elif color == 'purple':
                rgb = (0.5, 0, 0.5)
            elif color == 'darkviolet':
                rgb = (0.6, 0, 0.8)
            elif color == 'cyan':
                rgb = (0, 1, 1)
            elif color == 'darkcyan':
                rgb = (0, 0.5, 0.5)
            elif color == 'gold':
                rgb = (1, 0.84, 0)
            elif color == 'brown':
                rgb = (0.65, 0.16, 0.16)
            else:
                rgb = (0.5, 0.5, 0.5)  # Default to gray
                
            mask_rgb[..., 0] = rgb[0] * blurred_mask  # R
            mask_rgb[..., 1] = rgb[1] * blurred_mask  # G
            mask_rgb[..., 2] = rgb[2] * blurred_mask  # B
            mask_rgb[..., 3] = 0.3 * blurred_mask     # Alpha
            plt.imshow(mask_rgb)
            
            # Find and draw contours
            contours, _ = cv2.findContours(
                (blurred_mask > 0.3).astype(np.uint8), 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_NONE
            )
            
            # Draw only the significant contours with smoothing
            for contour in contours:
                if cv2.contourArea(contour) > 50:  # Lower threshold for smaller structures
                    contour = contour.squeeze()
                    if len(contour.shape) == 2 and len(contour) > 5:
                        try:
                            x, y = contour[:, 0], contour[:, 1]
                            tck, u = splprep([x, y], s=3.0, per=True)  # Less smoothing
                            unew = np.linspace(0, 1.0, 200)
                            out = splev(unew, tck)
                            plt.plot(out[0], out[1], color=color, linewidth=1.5, alpha=0.9)
                        except Exception:
                            # Fallback to approxPolyDP with less aggressive smoothing
                            epsilon = 0.002 * cv2.arcLength(contour, True)
                            smooth_contour = cv2.approxPolyDP(contour, epsilon, True)
                            contour_points = smooth_contour.squeeze()
                            if len(contour_points.shape) == 2 and len(contour_points) > 3:
                                plt.plot(contour_points[:, 0], contour_points[:, 1], 
                                         color=color, linewidth=1.5, alpha=0.9)
        
        plt.title(f"{i}: {target}", fontsize=8)
        plt.axis("off")
    
    fig2.tight_layout()
    fig2.subplots_adjust(top=0.87, wspace=0.05, hspace=0.2)
    fig2.suptitle("All Anatomical Targets with Translucent Overlays and Contours", fontsize=16)
    fig2.savefig("all_segmentation_targets.png", bbox_inches='tight', dpi=300)
    
    # Create a plot showing grouped anatomical structures (Figure 3)
    fig3 = plt.figure(num=3, figsize=(20, 15))
    
    # Define groups of related targets
    target_groups = {
        "Skeletal structures": [0, 1, 2, 3, 13],  # Left/Right Clavicle, Left/Right Scapula, Spine
        "Lungs and airways": [4, 5, 6, 7, 10, 12],  # Left/Right Lung, Left/Right Hilus Pulmonis, Facies Diaphragmatica (Diaphragm), Weasand
        "Cardiovascular": [8, 9, 11],            # Heart, Aorta, Mediastinum
    }
    
    # Define colors for each group
    group_colors = {
        "Skeletal structures": ['red', 'darkred', 'firebrick', 'indianred', 'maroon'],
        "Lungs and airways": ['blue', 'darkblue', 'royalblue', 'steelblue', 'navy', 'cornflowerblue'],
        "Cardiovascular": ['purple', 'darkviolet', 'magenta']
    }
    
    # Create a 1x3 grid for the three groups
    for i, (group_name, target_indices) in enumerate(target_groups.items()):
        plt.subplot(1, 3, i+1)
        
        # Show the original image as background
        plt.imshow(resized_img, cmap="gray")
        plt.title(group_name, fontsize=12)
        
        # Create a list to store legend elements
        legend_elements = []
        
        # Process each target in this group
        for j, target_idx in enumerate(target_indices):
            target_name = targets[target_idx]
            color = group_colors[group_name][j]
            
            # Only process if there's a reasonable prediction
            if mask_probs[target_idx].max() > 0.1:
                # Create clean binary mask with threshold
                binary_mask = (mask_probs[target_idx] > 0.3).astype(np.uint8)
                
                # Smooth the mask with morphological operations and Gaussian blur
                kernel_size = max(5, int(15 * binary_mask.sum() / (512*512)))  # Adaptive kernel size
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
                closed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
                blurred_mask = cv2.GaussianBlur(closed_mask, (21, 21), 0)
                
                # Convert color name to RGB
                if color == 'red':
                    rgb = (1, 0, 0)
                elif color == 'darkred':
                    rgb = (0.5, 0, 0)
                elif color == 'firebrick':
                    rgb = (0.7, 0.13, 0.13)
                elif color == 'indianred':
                    rgb = (0.8, 0.36, 0.36)
                elif color == 'maroon':
                    rgb = (0.5, 0, 0)
                elif color == 'blue':
                    rgb = (0, 0, 1)
                elif color == 'darkblue':
                    rgb = (0, 0, 0.55)
                elif color == 'royalblue':
                    rgb = (0.25, 0.41, 0.88)
                elif color == 'steelblue':
                    rgb = (0.27, 0.51, 0.71)
                elif color == 'navy':
                    rgb = (0, 0, 0.5)
                elif color == 'green':
                    rgb = (0, 1, 0)
                elif color == 'darkgreen':
                    rgb = (0, 0.5, 0)
                elif color == 'purple':
                    rgb = (0.5, 0, 0.5)
                elif color == 'darkviolet':
                    rgb = (0.58, 0, 0.83)
                else:
                    rgb = (0.5, 0.5, 0.5)  # Default to gray
                
                # Add translucent overlay
                mask_rgb = np.zeros((blurred_mask.shape[0], blurred_mask.shape[1], 4), dtype=np.float32)
                mask_rgb[..., 0] = rgb[0] * blurred_mask  # R
                mask_rgb[..., 1] = rgb[1] * blurred_mask  # G
                mask_rgb[..., 2] = rgb[2] * blurred_mask  # B
                mask_rgb[..., 3] = 0.3 * blurred_mask     # Alpha
                plt.imshow(mask_rgb)
                
                # Find and draw contours
                contours, _ = cv2.findContours(
                    (blurred_mask > 0.3).astype(np.uint8), 
                    cv2.RETR_EXTERNAL, 
                    cv2.CHAIN_APPROX_NONE
                )
                
                # Draw only the significant contours with smoothing
                for contour in contours:
                    if cv2.contourArea(contour) > 50:  # Lower threshold for smaller structures
                        contour = contour.squeeze()
                        if len(contour.shape) == 2 and len(contour) > 5:
                            try:
                                x, y = contour[:, 0], contour[:, 1]
                                tck, u = splprep([x, y], s=3.0, per=True)
                                unew = np.linspace(0, 1.0, 200)
                                out = splev(unew, tck)
                                plt.plot(out[0], out[1], color=color, linewidth=1.5, alpha=0.9)
                            except Exception:
                                epsilon = 0.002 * cv2.arcLength(contour, True)
                                smooth_contour = cv2.approxPolyDP(contour, epsilon, True)
                                contour_points = smooth_contour.squeeze()
                                if len(contour_points.shape) == 2 and len(contour_points) > 3:
                                    plt.plot(contour_points[:, 0], contour_points[:, 1], 
                                            color=color, linewidth=1.5, alpha=0.9)
                
                # Add to legend
                legend_elements.append(
                    Patch(facecolor=(rgb[0], rgb[1], rgb[2], 0.3),
                          edgecolor=color,
                          label=f"{target_idx}: {target_name}")
                )
        
        # Add legend with appropriate size based on number of elements
        fontsize = 9 if len(legend_elements) <= 3 else 7
        if legend_elements:  # Only add legend if there are elements
            # Position the legend below the subplot
            plt.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.15), 
                      fontsize=fontsize, ncol=min(3, len(legend_elements)))
        
        plt.axis("off")
    
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.05, hspace=0.1, bottom=0.2)  # Increased bottom margin for legends
    plt.suptitle("Grouped Anatomical Targets with Translucent Overlays and Contours", fontsize=16)
    plt.savefig("grouped_segmentation_targets.png", bbox_inches='tight', dpi=300)

    # =============================
    # GradCAM + Grouped Overlays
    # =============================
    # We now create a figure with two subplots:
    #   (1) Cardiomegaly: GradCAM heatmap + Heart (8), Aorta (9), Mediastinum (11)
    #   (2) Effusion:    GradCAM heatmap + Left/Right Lung (4,5) + Diaphragm (10)

    try:
        cls_model = get_model()
        pathologies = [p.lower() for p in cls_model.pathologies]
        # Dynamically obtain indices to avoid hard-coding
        cardiomegaly_idx = pathologies.index('cardiomegaly') if 'cardiomegaly' in pathologies else None
        effusion_idx = pathologies.index('effusion') if 'effusion' in pathologies else None
    except Exception as e:
        print(f"[GradCAM] Could not load classification model / pathologies: {e}")
        cardiomegaly_idx = effusion_idx = None

    if cardiomegaly_idx is not None and effusion_idx is not None:
        # Prepare classification input tensor
        cls_tensor = preprocess_cxr(img_np).to(next(cls_model.parameters()).device)
        if cls_tensor.dim() == 3:  # (1,H,W) -> add batch
            cls_tensor = cls_tensor.unsqueeze(0)
        cls_tensor.requires_grad = True

        # Helper to compute heatmap resized to segmentation resolution
        def compute_heatmap(model, layer, input_tensor, class_idx, out_shape):
            cam = GradCAMWrapper(model, layer)
            heat = cam.generate_heatmap(input_tensor, class_idx=class_idx)  # (224,224) typically
            heat_resized = cv2.resize(heat, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_LINEAR)
            # Normalize 0-1
            if heat_resized.max() > 0:
                heat_resized = (heat_resized - heat_resized.min()) / (heat_resized.max() - heat_resized.min())
            else:
                heat_resized = np.zeros_like(heat_resized)
            return heat_resized

        # Choose an internal layer that balanced focus previously (transition3 if available)
        target_layer = getattr(cls_model.features, 'transition3', cls_model.features.denseblock4)

        cardiomegaly_heat = compute_heatmap(cls_model, target_layer, cls_tensor, cardiomegaly_idx, mask.shape)
        effusion_heat     = compute_heatmap(cls_model, target_layer, cls_tensor, effusion_idx, mask.shape)

        # Custom blue→green→orange→red colormap for GradCAM
        gradient_cmap = LinearSegmentedColormap.from_list(
            'blue_green_orange_red',
            [
                (0.0,  '#0000FF'),  # Blue
                (0.33, '#00FF7F'),  # Spring Green (slightly warmer than pure green for smoother blend)
                (0.66, '#FFA500'),  # Orange
                (1.0,  '#FF0000')   # Red
            ]
        )

        # Group definitions
        cardio_classes = [8, 9, 11]
        effusion_classes = [4, 5, 10]

        # Color palette for segmentation overlays (reuse distinct colors)
        cardio_colors = ['red', 'orange', 'purple']  # Heart, Aorta, Mediastinum
        effusion_colors  = ['blue', 'cyan', 'gold']  # L Lung, R Lung, Diaphragm

        def color_name_to_rgb(name):
            table = {
                'red': (1,0,0), 'orange': (1,0.5,0), 'purple': (0.6,0,0.8), 'blue': (0,0,1),
                'cyan': (0,1,1), 'green': (0,1,0), 'lime': (0.7,1,0.3)
            }
            return table.get(name, (0.5,0.5,0.5))

        def overlay_group(ax, base_img, heatmap, classes, colors, title, restrict_to_classes=True):
            ax.imshow(base_img, cmap='gray')

            # Optionally restrict heatmap to union of specified segmentation classes
            masked_heat = heatmap.copy()
            if restrict_to_classes:
                # Build union mask from discrete segmentation label map (mask) using class indices
                seg_union = np.isin(mask, classes)
                masked_heat *= seg_union.astype(np.float32)
                # Renormalize inside region to preserve dynamic range if any activation remains
                region_max = masked_heat.max()
                if region_max > 0:
                    masked_heat = masked_heat / region_max
            # GradCAM heatmap as semi-transparent custom colormap
            heat_rgba = gradient_cmap(masked_heat)
            heat_rgba[..., 3] = masked_heat * 0.55  # alpha scaled by intensity
            ax.imshow(heat_rgba)

            legend_elements = []
            for cls_idx, col_name in zip(classes, colors):
                if cls_idx >= len(mask_probs):
                    continue
                prob_map = mask_probs[cls_idx]
                if prob_map.max() < 0.1:
                    continue
                binary_mask = (prob_map > 0.3).astype(np.uint8)
                # Gentle smoothing for cleaner contours only
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
                closed = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
                blurred = cv2.GaussianBlur(closed, (11,11), 0)
                # Contours (no fill overlay)
                contours, _ = cv2.findContours((blurred>0.3).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for cnt in contours:
                    if cv2.contourArea(cnt) > 40:
                        pts = cnt.squeeze()
                        if pts.ndim == 2 and len(pts) > 5:
                            try:
                                x,y = pts[:,0], pts[:,1]
                                tck,_ = splprep([x,y], s=2.0, per=True)
                                unew = np.linspace(0,1,150)
                                out = splev(unew, tck)
                                ax.plot(out[0], out[1], color=col_name, linewidth=1.6, alpha=0.95)
                            except Exception:
                                ax.plot(pts[:,0], pts[:,1], color=col_name, linewidth=1.4, alpha=0.95)
                # Legend patch with no facecolor just contour color
                legend_elements.append(Patch(facecolor='none', edgecolor=col_name, label=f"{cls_idx}: {targets[cls_idx]}"))
            ax.set_title(title, fontsize=11)
            ax.axis('off')
            if legend_elements:
                ax.legend(
                    handles=legend_elements,
                    loc='lower center',
                    bbox_to_anchor=(0.5,-0.10),  # slightly lower to accommodate larger text
                    fontsize=9,
                    ncol=min(3, len(legend_elements))
                )

        # Build figure (Figure 4)
        fig4, axes = plt.subplots(1,2, num=4, figsize=(14,7))
        overlay_group(axes[0], resized_img, cardiomegaly_heat, cardio_classes, cardio_colors, 'Cardiomegaly GradCAM + Segmentation', restrict_to_classes=True)
        overlay_group(axes[1], resized_img, effusion_heat, effusion_classes, effusion_colors, 'Effusion GradCAM + Segmentation', restrict_to_classes=True)
        fig4.suptitle('Pathology-Specific GradCAM (Cardiomegaly & Effusion) with Anatomical Contours', fontsize=16)
        fig4.tight_layout()

        # Insert vertical colorbar between subplots as heatmap legend
        fig4.canvas.draw_idle()  # ensure layout positions are computed
        pos0 = axes[0].get_position()
        pos1 = axes[1].get_position()
        gap_left, gap_right = pos0.x1, pos1.x0
        gap_width = gap_right - gap_left
        cbar_width = min(0.02, gap_width * 0.6)
        cbar_x = gap_left + (gap_width - cbar_width) / 2
        cbar_y = min(pos0.y0, pos1.y0)
        cbar_height = max(pos0.y1, pos1.y1) - cbar_y
        cax = fig4.add_axes([cbar_x, cbar_y, cbar_width, cbar_height])
        sm = plt.cm.ScalarMappable(cmap=gradient_cmap, norm=plt.Normalize(vmin=0, vmax=1))
        sm.set_array([])
        cbar = fig4.colorbar(sm, cax=cax)
        cbar.set_label('GradCAM Intensity', fontsize=10)
        cbar.ax.tick_params(labelsize=8)

        fig4.subplots_adjust(top=0.90, bottom=0.12)
        fig4.savefig('gradcam_cardiomegaly_effusion.png', dpi=300, bbox_inches='tight')
    else:
        print("[GradCAM] Skipping pathology GradCAM figure (Cardiomegaly or Effusion index not found).")

    # Show all numbered figures (1-4) at once
    plt.show()

if __name__ == "__main__":
    test_segmentation_on_image("/Users/kaltisami/Downloads/00000001_001.png")

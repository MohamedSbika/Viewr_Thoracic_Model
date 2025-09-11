import os
import uuid
import boto3
from fastapi import APIRouter, UploadFile, HTTPException, File, Query, Form
from fastapi.responses import FileResponse
from io import BytesIO
from typing import Optional
import numpy as np
import time
import matplotlib.pyplot as plt
from PIL import Image

# Import the actual segmentation model
from models.segmentation import segment_anatomy

# ─── MinIO and S3 Configuration ─────────────────────────────────
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_BUCKET_NAME = os.getenv("STORAGE_BUCKET")

# Check if MinIO is properly configured
MINIO_CONFIGURED = all([MINIO_ACCESS_KEY, MINIO_SECRET_KEY, MINIO_BUCKET_NAME])

# Initialize MinIO client only if configured
s3 = None
if MINIO_CONFIGURED:
    try:
        s3 = boto3.client(
            "s3",
            endpoint_url=MINIO_ENDPOINT,
            aws_access_key_id=MINIO_ACCESS_KEY,
            aws_secret_access_key=MINIO_SECRET_KEY,
        )
    except Exception as e:
        print(f"Warning: Could not initialize MinIO client: {e}")
        MINIO_CONFIGURED = False

# ─── Helper Functions ──────────────────────────────────────────
def _save_image_locally(image_buffer: BytesIO, filename: str, folder_path: str = "") -> str:
    """Save image buffer to local filesystem and return the full file path."""
    try:
        # Create local directory structure
        base_dir = "/tmp/cxr-ai-outputs"  # Use /tmp for temporary files
        if folder_path:
            full_dir = os.path.join(base_dir, folder_path)
        else:
            full_dir = base_dir
            
        os.makedirs(full_dir, exist_ok=True)
        
        # Save the file
        file_path = os.path.join(full_dir, filename)
        image_buffer.seek(0)
        with open(file_path, 'wb') as f:
            f.write(image_buffer.read())
        
        # Return the full absolute file path
        return file_path
    except Exception as e:
        print(f"Local file save error: {str(e)}")
        return f"error_saving_file_{filename}"

def _upload_to_minio(file_data: BytesIO, filename: str, folder_path: str = ""):
    """Upload file to MinIO and return the public URL."""
    if not MINIO_CONFIGURED or s3 is None:
        # Return a placeholder URL if MinIO is not configured
        return f"data:image/png;base64,placeholder_for_{filename}"
    
    try:
        # Ensure bucket exists
        try:
            s3.head_bucket(Bucket=MINIO_BUCKET_NAME)
        except:
            try:
                s3.create_bucket(Bucket=MINIO_BUCKET_NAME)
            except Exception as bucket_error:
                print(f"Warning: Could not create bucket {MINIO_BUCKET_NAME}: {bucket_error}")
                return f"data:image/png;base64,placeholder_for_{filename}"
        
        # Create full key with folder path
        full_key = f"{folder_path}/{filename}" if folder_path else filename
        
        s3.put_object(
            Bucket=MINIO_BUCKET_NAME,
            Key=full_key,
            Body=file_data,
            ContentType="image/png",
        )
        
        # Generate API download URL with URL encoding
        import urllib.parse
        encoded_key = urllib.parse.quote(full_key, safe='')
        url = f"http://127.0.0.1:9001/api/v1/buckets/{MINIO_BUCKET_NAME}/objects/download?preview=true&prefix={encoded_key}&version_id=null"
        return url
    except Exception as e:
        print(f"MinIO upload error: {str(e)}")
        # Return placeholder instead of failing
        return f"data:image/png;base64,placeholder_for_{filename}"



def generate_mask_image(original_img: np.ndarray, prob_map: np.ndarray, title: str, mask_color='yellow') -> BytesIO:
    """Generate mask overlay on original image with low opacity colored region."""
    # Calculate figure size to match exact pixel dimensions
    height, width = original_img.shape
    dpi = 100
    figsize = (width/dpi, height/dpi)
    
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Show original image
    ax.imshow(original_img, cmap="gray")
    
    # Create colored mask overlay with low opacity
    colored_mask = np.zeros((*prob_map.shape, 4))  # RGBA
    mask_binary = prob_map > 0.5
    
    # Set color based on mask_color
    color_map = {
        'red': [1, 0, 0, 0.4],
        'blue': [0, 0, 1, 0.4], 
        'green': [0, 1, 0, 0.4],
        'yellow': [1, 1, 0, 0.4],
        'purple': [0.5, 0, 0.5, 0.4]
    }
    
    if mask_color in color_map:
        colored_mask[mask_binary] = color_map[mask_color]
    else:
        colored_mask[mask_binary] = [1, 1, 0, 0.4]  # Default to yellow
    
    # Overlay the colored mask
    ax.imshow(colored_mask)
    
    # Add contour lines for clear boundaries
    ax.contour(prob_map, colors=[mask_color], linewidths=2, levels=[0.5])
    
    ax.set_title(title)
    ax.axis('off')
    
    # Remove all margins and padding to preserve exact pixel dimensions
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)  # Flip Y axis for image coordinates
    
    # Save to BytesIO with exact pixel dimensions
    buf = BytesIO()
    plt.savefig(buf, format="PNG", dpi=dpi, bbox_inches=None, pad_inches=0)
    buf.seek(0)
    plt.close(fig)  # Close figure to free memory
    return buf

def generate_overlay_image(original_img: np.ndarray, mask_probs: np.ndarray, targets: list) -> BytesIO:
    """Generate overlay image with segmentation probability maps contours on original image."""
    # Calculate figure size to match exact pixel dimensions
    height, width = original_img.shape
    dpi = 100
    figsize = (width/dpi, height/dpi)
    
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Show original image
    ax.imshow(original_img, cmap="gray", alpha=0.9)
    
    # Define colors for Left Lung, Right Lung, Heart (matching test script)
    colors = ['red', 'blue', 'green']  # Red=Left Lung, Blue=Right Lung, Green=Heart
    anatomical_indices = [4, 5, 8]  # Left Lung (4), Right Lung (5), Heart (8)
    
    # Add contour lines for each anatomical region
    for idx, i in enumerate(anatomical_indices):
        if i < len(mask_probs):
            ax.contour(mask_probs[i], colors=[colors[idx]], linewidths=2.5, levels=[0.5])
    
    ax.set_title("Original Image with Segmentation Probability Maps Overlay")
    ax.axis('off')
    
    # Remove all margins and padding to preserve exact pixel dimensions
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)  # Flip Y axis for image coordinates
    
    # Save to BytesIO with exact pixel dimensions
    buf = BytesIO()
    plt.savefig(buf, format="PNG", dpi=dpi, bbox_inches=None, pad_inches=0)
    buf.seek(0)
    plt.close(fig)  # Close figure to free memory
    return buf

# ─── Segmentation Route ────────────────────────────────────────
router = APIRouter(prefix="/predict", tags=["predict"])

@router.post("/segmentation", summary="Run image segmentation")
async def segment_endpoint(
    file: UploadFile = File(...),
    establishment_id: str = Form("", description="Establishment identifier (auto-generated if empty)"),
    patient_id: str = Form("", description="Patient ID (auto-generated if empty)"),
    study_id: str = Form("", description="Study ID (auto-generated if empty)"),
):
    try:
        # Generate establishment, patient and study IDs if not provided
        if not establishment_id or establishment_id.strip() == "":
            establishment_id = f"EST_{uuid.uuid4().hex[:8].upper()}"
        if not patient_id or patient_id.strip() == "":
            patient_id = f"PAT_{uuid.uuid4().hex[:8].upper()}"
        if not study_id or study_id.strip() == "":
            study_id = f"STU_{uuid.uuid4().hex[:8].upper()}"
        
        # Create folder structure path
        study_path = f"patients/{patient_id}/studies/{study_id}"
        
        # 1) Validate MIME type
        if file.content_type not in {"image/jpeg", "image/png", "application/dicom", "image/dicom"}:
            raise HTTPException(400, detail="Unsupported file type")

        # 2) Read file (streaming, capped)
        file_data = await file.read()
        if not file_data:
            raise HTTPException(400, detail="Empty file")

        # 3) Decode image
        try:
            img = Image.open(BytesIO(file_data)).convert("L")
            original_size = img.size  # Store original dimensions (width, height)
        except Exception as exc:
            raise HTTPException(400, detail=f"Invalid image data: {exc}")

        # 4) Inference (Segmentation)
        tic = time.time()

        # Convert to numpy array for segmentation
        img_array = np.array(img).astype(np.uint8)

        # Run actual segmentation model
        seg_mask, mask_probs, targets = segment_anatomy(img_array)
        
        # Define key anatomical regions we're interested in
        key_regions = {"Left Lung": 4, "Right Lung": 5, "Heart": 8}
        
        # Calculate segmentation quality metrics
        quality_metrics = {}
        for target_name, class_idx in key_regions.items():
            prob_map = mask_probs[class_idx]
            if prob_map.max() > 0:
                # Calculate confidence metrics
                mean_confidence = float(prob_map[prob_map > 0.1].mean()) if (prob_map > 0.1).any() else 0.0
                max_confidence = float(prob_map.max())
                coverage_area = float((prob_map > 0.5).sum())
                
                quality_metrics[target_name] = {
                    "mean_confidence": round(mean_confidence, 3),
                    "max_confidence": round(max_confidence, 3),
                    "coverage_pixels": int(coverage_area),
                    "quality_score": round((mean_confidence + max_confidence) / 2, 3)
                }
        
        # Overall segmentation quality assessment
        overall_quality = np.mean([metrics["quality_score"] for metrics in quality_metrics.values()]) if quality_metrics else 0.0
        quality_level = "High" if overall_quality > 0.7 else "Medium" if overall_quality > 0.5 else "Low"
        
        # Always use original image size to ensure output matches input
        display_size = original_size
        # Keep original image at its native size
        display_img = np.array(img)
        
        # Save original image to the study folder
        original_filename = f"original_{file.filename}" if file.filename else f"original_image_{uuid.uuid4().hex[:8]}.jpg"
        try:
            # Convert PIL image to BytesIO
            original_buf = BytesIO()
            img.save(original_buf, format='PNG')
            original_buf.seek(0)
            
            # Save original as downloadable local file
            original_url = _save_image_locally(original_buf, original_filename, study_path)
        except Exception as e:
            print(f"Error saving original image: {e}")
            original_url = "error_saving_original"
        
        coverage_percent = {}
        masks_urls = {}

        # 5) Generate Mask Image and Upload to MinIO
        # Focus on key anatomical regions already defined above
        region_colors = {"Left Lung": "red", "Right Lung": "blue", "Heart": "green"}
        
        for target_name, class_idx in key_regions.items():
            # Use probability maps directly instead of argmax mask
            prob_map = mask_probs[class_idx]  # Get probability map for this class
            
            # Always resize probability map to match original image dimensions
            prob_map_resized = np.array(Image.fromarray(prob_map).resize(display_size, Image.BILINEAR))
            
            # Create binary mask from probability map (threshold at 0.5)
            class_mask = (prob_map_resized >= 0.5)
            
            if class_mask.any():
                coverage_percent[target_name] = round(class_mask.sum() / class_mask.size * 100, 2)

                # Generate unique filename for each mask using the target and UUID
                mask_filename = f"segmentation_mask_{target_name.replace(' ', '_')}_{uuid.uuid4()}.png"
                
                try:
                    # Create mask overlay on display image with anatomically appropriate colors
                    mask_image = generate_mask_image(display_img, prob_map_resized,
                                                   title=f"Segmentation Mask {target_name}", 
                                                   mask_color=region_colors[target_name])
                    
                    # Save mask as downloadable local file
                    mask_url = _save_image_locally(mask_image, mask_filename, study_path)
                    
                    masks_urls[target_name] = mask_url
                except Exception as mask_error:
                    print(f"Error generating mask for {target_name}: {mask_error}")
                    masks_urls[target_name] = f"error_generating_mask_for_{target_name}"

        # 6) Generate and upload overlay image
        overlay_url = None
        try:
            # Always resize all probability maps to match original image dimensions
            resized_mask_probs = []
            for i in range(len(mask_probs)):
                resized_prob = np.array(Image.fromarray(mask_probs[i]).resize(display_size, Image.BILINEAR))
                resized_mask_probs.append(resized_prob)
            resized_mask_probs = np.array(resized_mask_probs)
                
            overlay_image = generate_overlay_image(display_img, resized_mask_probs, targets)
            overlay_filename = f"segmentation_overlay_{uuid.uuid4()}.png"
            
            # Save overlay as downloadable local file instead of base64
            overlay_url = _save_image_locally(overlay_image, overlay_filename, study_path)
        except Exception as overlay_error:
            print(f"Error generating overlay image: {overlay_error}")
            overlay_url = "error_generating_overlay"

        inference_ms = int((time.time() - tic) * 1e3)

        return {
            "establishment_id": establishment_id,
            "patient_id": patient_id,
            "study_id": study_id,
            "study_path": study_path,
            "original_image": original_url,
            "masks": masks_urls,
            "overlay": overlay_url,
            "coverage_percent": coverage_percent,
            "quality_metrics": quality_metrics,
            "overall_quality_score": round(overall_quality, 3),
            "quality_level": quality_level,
            "total_anatomical_regions": len(targets),
            "segmented_regions": list(key_regions.keys()),
            "model_version": "xrv.baseline_models.chestx_det.PSPNet_Enhanced",
            "inference_ms": inference_ms,
            "minio_configured": MINIO_CONFIGURED,
            "return_format": "local_file_url",
            "original_size": {"width": original_size[0], "height": original_size[1]},
            "display_size": {"width": display_size[0], "height": display_size[1]},
            "size_preservation": {
                "size_preserved": True  # Always true now since we always preserve original size
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Segmentation processing failed: {str(e)}")

# @router.get("/downloads/{file_path:path}", summary="Download generated images")
# async def download_file(file_path: str):
#     """Download endpoint for locally saved overlay and mask images."""
#     try:
#         # Construct the full file path
#         base_dir = "/tmp/cxr-ai-outputs"
#         full_path = os.path.join(base_dir, file_path)
        
#         # Security check - ensure the path is within our base directory
#         if not os.path.abspath(full_path).startswith(os.path.abspath(base_dir)):
#             raise HTTPException(status_code=403, detail="Access denied")
        
#         # Check if file exists
#         if not os.path.exists(full_path):
#             raise HTTPException(status_code=404, detail="File not found")
        
#         # Return the file
#         return FileResponse(
#             path=full_path,
#             media_type="image/png",
#             filename=os.path.basename(file_path)
#         )
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"File download failed: {str(e)}")

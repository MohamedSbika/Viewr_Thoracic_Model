# api/routes/full.py
from __future__ import annotations
import io, os, time, uuid, asyncio, urllib.parse
from typing import Dict, Any, List

import numpy as np
import torchxrayvision as xrv
import boto3, botocore
from PIL import Image
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

# ─── Storage Configuration ────────────────────────────────────────────────
PROVIDER      = os.getenv("STORAGE_PROVIDER", "s3").lower()
BUCKET        = os.getenv("STORAGE_BUCKET")
REGION        = os.getenv("AWS_REGION", "us-east-1")

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")

# Credential fall-through
MINIO_ACCESS  = (os.getenv("MINIO_ACCESS_KEY")
                 or os.getenv("MINIO_ROOT_USER")
                 or os.getenv("AWS_ACCESS_KEY_ID"))
MINIO_SECRET  = (os.getenv("MINIO_SECRET_KEY")
                 or os.getenv("MINIO_ROOT_PASSWORD")
                 or os.getenv("AWS_SECRET_ACCESS_KEY"))

# ─── Storage Client ───────────────────────────────────────────────────────
s3_client = None
if BUCKET:  # Only initialize if bucket is configured
    if PROVIDER == "minio":
        s3_client = boto3.client(
            "s3",
            endpoint_url=MINIO_ENDPOINT,
            aws_access_key_id=MINIO_ACCESS,
            aws_secret_access_key=MINIO_SECRET,
            region_name=REGION,
        )
    else:  # AWS
        s3_client = boto3.client("s3", region_name=REGION)

def ensure_bucket_exists():
    """Ensure bucket exists in MinIO (noop on AWS)"""
    if PROVIDER == "minio" and s3_client:
        try:
            s3_client.head_bucket(Bucket=BUCKET)
        except botocore.exceptions.ClientError:
            try:
                s3_client.create_bucket(Bucket=BUCKET)
            except Exception as e:
                print(f"Warning: Could not create bucket {BUCKET}: {e}")

async def upload_file_to_storage(file_data: bytes, filename: str, key_prefix: str = "full-analysis") -> Dict[str, Any]:
    """Upload file to configured storage and return file info"""
    if not s3_client or not BUCKET:
        return {"uploaded": False, "reason": "Storage not configured"}
    
    try:
        ensure_bucket_exists()
        
        ext = os.path.splitext(filename)[1] or ""
        key = f"{key_prefix}/{uuid.uuid4()}{ext}"
        
        s3_client.put_object(
            Bucket=BUCKET,
            Key=key,
            Body=file_data,
            ContentType="image/jpeg",  # Assuming CXR images
            ACL='public-read'
        )
        
        # Generate URL
        if PROVIDER == "minio":
            parsed = urllib.parse.urlparse(MINIO_ENDPOINT)
            base_host = f"{parsed.scheme}://{parsed.hostname}"
            console_port = "51978"
            url = f"{base_host}:{console_port}/api/v1/buckets/{BUCKET}/objects/download?preview=true&prefix={urllib.parse.quote(key, safe='')}&version_id=null"
        else:
            try:
                url = s3_client.generate_presigned_url(
                    'get_object',
                    Params={
                        'Bucket': BUCKET, 
                        'Key': key,
                        'ResponseContentDisposition': 'inline'
                    },
                    ExpiresIn=604000  # 1 week
                )
            except Exception as e:
                url = f"https://{BUCKET}.s3.{REGION}.amazonaws.com/{key}"
        
        return {
            "uploaded": True,
            "filename": filename,
            "size_bytes": len(file_data),
            "url": url,
            "key": key
        }
    
    except Exception as e:
        print(f"Upload error: {e}")
        return {"uploaded": False, "reason": str(e)}

async def upload_bytesio_to_storage(buffer: io.BytesIO, filename: str, key_prefix: str = "full-analysis") -> Dict[str, Any]:
    """Upload BytesIO buffer to configured storage and return file info"""
    buffer.seek(0)  # Reset buffer position
    file_data = buffer.read()
    buffer.seek(0)  # Reset again for potential reuse
    return await upload_file_to_storage(file_data, filename, key_prefix)

# ─── Pipeline helpers ─────────────────────────────────────────────────────
from models.classification import classify_batch, get_model as get_cls_model
from models.segmentation  import segment_anatomy, get_model as get_seg_model
from models.gradcam       import (
    GradCAMWrapper, get_optimal_gradcam_config, overlay_gradcam_with_contours
)
from models.preprocessing import preprocess_cxr
from models.report_generation import create_report_generator

# borrow helpers that already know how to write PNGs to /tmp and return a path
from routes.segment import _save_image_locally, generate_overlay_image
from routes.gradcam import overlay_to_bytesio      # turn RGB float → BytesIO

router = APIRouter(prefix="/predict", tags=["predict"])

# ─── One‑time heavy initialisation ────────────────────────────────────────
print("🔧 Loading classification and segmentation models…")
cls_model = get_cls_model()
seg_model = get_seg_model()
print("✅ Models loaded.")

print("🔧 Preparing GradCAM wrappers…")
_gradcam_layers: Dict[str, GradCAMWrapper] = {}
for layer_name in ("denseblock4", "transition3", "denseblock3"):
    _gradcam_layers[layer_name] = GradCAMWrapper(
        cls_model, getattr(cls_model.features, layer_name)
    )
print(f"✅ GradCAM wrappers ready: {list(_gradcam_layers)}")

print("🔧 Initialising report generator…")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_KEY_HERE")
vlm_generator = create_report_generator(GEMINI_API_KEY)
print(f"✅ Report generator initialised: {vlm_generator is not None}")

# ─── Route ────────────────────────────────────────────────────────────────
@router.post("/full-analysis", summary="Classification + Segmentation + GradCAM + Report Generation")
async def full_analysis_endpoint(
    file: UploadFile = File(..., description="JPEG/PNG/DICOM CXR"),
    establishment_id: str = Form("", description="Optional establishment ID"),
    patient_id:     str = Form("",  description="Optional patient ID"),
    study_id:       str = Form("",  description="Optional study ID"),
):
    print("🚀 Received /full-analysis request")

    # ── IDs ────────────────────────────────────────────────────────────
    if not establishment_id.strip():
        establishment_id = f"EST_{uuid.uuid4().hex[:8].upper()}"
    if not patient_id.strip():
        patient_id = f"PAT_{uuid.uuid4().hex[:8].upper()}"
    if not study_id.strip():
        study_id = f"STU_{uuid.uuid4().hex[:8].upper()}"
    print(f"IDs ▶️  EST={establishment_id}, PAT={patient_id}, STU={study_id}")

    # folder for any PNG artefacts
    study_path = f"patients/{patient_id}/studies/{study_id}/full"
    os.makedirs(os.path.join("/tmp/cxr-ai-outputs", study_path), exist_ok=True)

    # ── Image load ─────────────────────────────────────────────────────
    raw = await file.read()
    try:
        pil = Image.open(io.BytesIO(raw)).convert("L")
    except Exception as e:
        raise HTTPException(400, f"Bad image: {e}")
    img_u8 = np.asarray(pil, np.uint8)
    H, W = img_u8.shape
    print(f"📷 Image loaded ({H}×{W})")

    # ── Upload original image to storage ──────────────────────────────
    upload_info = await upload_file_to_storage(raw, file.filename or "cxr_image.jpg", f"full-analysis/{study_id}")
    if upload_info["uploaded"]:
        print(f"📤 Original image uploaded: {upload_info['url']}")
    else:
        print(f"⚠️  Upload failed: {upload_info.get('reason', 'unknown')}")

    t_start = time.time()

    # 1️⃣ Classification ───────────────────────────────────────────────
    print("1️⃣ Starting classification…")
    t0 = time.time()
    class_dict32 = classify_batch([img_u8])[0]  # np.float32 values
    classification = {k: float(v) for k, v in class_dict32.items()}
    significant = [p for p, pr in classification.items() if pr > 0.3]
    t_class = time.time() - t0
    print(f"✅ Classification done in {t_class:.3f}s; "
          f"significant: {significant}")

    # 2️⃣ Segmentation ────────────────────────────────────────────────
    print("2️⃣ Starting segmentation…")
    t1 = time.time()
    
    # Use the EXACT same segmentation process as in test_segmentation.py
    print(f"Image shape: {img_u8.shape}, min: {img_u8.min()}, max: {img_u8.max()}")
    
    # Run segmentation pipeline - exact same call as test_segmentation.py
    seg_mask, mask_probs, seg_targets = segment_anatomy(img_u8)
    
    print(f"Mask shape: {seg_mask.shape}, unique labels: {np.unique(seg_mask)}")
    print(f"Probability maps shape: {mask_probs.shape}, targets: {seg_targets}")
    # Print mask_probs details for debugging consistency
    for i, target in enumerate(seg_targets):
        print(f"Target {i}: {target}, unique values in mask_probs: {np.unique(mask_probs[i])}")
    
    # Calculate coverage using the same method as in routes/segment.py (probability-based)
    total_px = img_u8.size
    coverage = {}
    for idx, name in enumerate(seg_targets):
        # Use probability maps with 0.5 threshold (consistent with individual segment route)
        prob_map = mask_probs[idx]
        class_mask = (prob_map >= 0.5)
        if class_mask.any():
            coverage[name] = round(float(class_mask.sum()) / total_px * 100, 1)
    t_seg = time.time() - t1
    print(f"✅ Segmentation done in {t_seg:.3f}s; coverage: {coverage}")

    # ── Create segmentation overlay PNG & store ───────────────────────
    # Use the EXACT same resizing approach as test_segmentation.py
    
    seg_overlay_upload_info = {"uploaded": False, "reason": "Not generated"}
    individual_segment_uploads = {}
    try:
        # Resize original image to match mask resolution (same as test_segmentation.py)
        pil_img = Image.fromarray(img_u8)
        resized_img = pil_img.resize(mask_probs[0].shape[::-1], Image.BILINEAR)
        resized_img_array = np.array(resized_img)
        
        # resize prob‑maps to the original resolution for storage/upload
        resized_maps = [
            np.array(Image.fromarray(p).resize((W, H), Image.BILINEAR))
            for p in mask_probs
        ]
        # resize seg_mask to original resolution ONCE and reuse
        seg_mask_resized = np.array(Image.fromarray(seg_mask).resize((W, H), Image.NEAREST))
        
        # Create and upload main segmentation overlay (all segments combined)
        overlay_buf = generate_overlay_image(img_u8, np.asarray(resized_maps), seg_targets)
        seg_overlay_name = f"segmentation_overlay_{uuid.uuid4().hex[:8]}.png"
        seg_overlay_path = _save_image_locally(overlay_buf, seg_overlay_name, study_path)
        
        # Upload main segmentation overlay to storage
        seg_overlay_upload_info = await upload_bytesio_to_storage(
            overlay_buf, seg_overlay_name, f"full-analysis/{study_id}/segmentation"
        )
        if seg_overlay_upload_info["uploaded"]:
            print(f"📤 Main segmentation overlay uploaded: {seg_overlay_upload_info['url']}")
        else:
            print(f"⚠️  Main segmentation overlay upload failed: {seg_overlay_upload_info.get('reason', 'unknown')}")
        
        # Create and upload individual segment overlays for ALL targets using probability maps
        for idx, segment_name in enumerate(seg_targets):
            try:
                # Use probability maps instead of mask for individual segments (like test_segmentation.py)
                prob_map = resized_maps[idx]  # Already resized to original image dimensions
                
                # Create binary mask from probability map with 0.5 threshold
                individual_mask = (prob_map >= 0.5).astype(np.uint8)
                
                # Create overlay for this specific segment
                segment_overlay = np.stack([img_u8]*3, axis=2).astype(np.float32) / 255.0
                
                # Apply color overlay where mask is present (even if minimal detection)
                if individual_mask.any():
                    # Use consistent colors matching test_segmentation.py
                    target_colors = [
                        'red', 'darkred', 'blue', 'darkblue', 'green', 'darkgreen',
                        'orange', 'darkorange', 'purple', 'darkviolet', 
                        'cyan', 'darkcyan', 'gold', 'brown'
                    ]
                    # Convert color names to RGB values
                    color_map = {
                        'red': [1.0, 0.0, 0.0], 'darkred': [0.5, 0.0, 0.0],
                        'blue': [0.0, 0.0, 1.0], 'darkblue': [0.0, 0.0, 0.5],
                        'green': [0.0, 1.0, 0.0], 'darkgreen': [0.0, 0.5, 0.0],
                        'orange': [1.0, 0.5, 0.0], 'darkorange': [1.0, 0.3, 0.0],
                        'purple': [0.5, 0.0, 0.5], 'darkviolet': [0.5, 0.0, 1.0],
                        'cyan': [0.0, 1.0, 1.0], 'darkcyan': [0.0, 0.5, 0.5],
                        'gold': [1.0, 0.8, 0.0], 'brown': [0.6, 0.3, 0.0]
                    }
                    
                    color_name = target_colors[idx % len(target_colors)]
                    color = color_map.get(color_name, [1.0, 0.0, 0.0])  # Default to red
                    
                    # Apply translucent color overlay
                    alpha = 0.3
                    for c in range(3):
                        segment_overlay[:, :, c] = np.where(
                            individual_mask > 0,
                            (1 - alpha) * segment_overlay[:, :, c] + alpha * color[c],
                            segment_overlay[:, :, c]
                        )
                    
                    # Convert to PIL and then to BytesIO
                    segment_overlay_pil = Image.fromarray((segment_overlay * 255).astype(np.uint8))
                    segment_buf = io.BytesIO()
                    segment_overlay_pil.save(segment_buf, format='PNG')
                    segment_buf.seek(0)
                    
                    # Upload individual segment
                    segment_filename = f"segment_{segment_name.replace(' ', '_').lower()}_{uuid.uuid4().hex[:8]}.png"
                    segment_upload_info = await upload_bytesio_to_storage(
                        segment_buf, segment_filename, f"full-analysis/{study_id}/segments"
                    )
                    
                    individual_segment_uploads[segment_name] = segment_upload_info
                    
                    if segment_upload_info["uploaded"]:
                        print(f"📤 Individual segment uploaded: {segment_name} -> {segment_upload_info['url']}")
                    else:
                        print(f"⚠️  Individual segment upload failed for {segment_name}: {segment_upload_info.get('reason', 'unknown')}")
                
                else:
                    # No detection for this segment - still include in response but mark as not detected
                    individual_segment_uploads[segment_name] = {
                        "uploaded": False,
                        "reason": "No detection above threshold",
                        "url": None
                    }
                    print(f"ℹ️  No detection for {segment_name}")
                        
            except Exception as e:
                print(f"⚠️  Individual segment overlay failed for {segment_name}: {e}")
                individual_segment_uploads[segment_name] = {
                    "uploaded": False,
                    "reason": f"Processing error: {str(e)}",
                    "url": None
                }
                        
    except Exception as e:
        print(f"⚠️  Seg overlay failed: {e}")
        seg_overlay_path = None
        seg_mask_resized = None

    segmentation: Dict[str, Any] = {
        "coverage_percent": coverage,
        "mask_shape": [int(x) for x in seg_mask.shape],
        "anatomical_classes": seg_targets,
        "overlay": seg_overlay_path,
        "overlay_upload": seg_overlay_upload_info,
        "individual_segment_uploads": individual_segment_uploads
    }

    # 3️⃣ Grad‑CAM ────────────────────────────────────────────────────
    print("3️⃣ Starting GradCAM analysis…")
    t2 = time.time()
    device = next(cls_model.parameters()).device
    inp = preprocess_cxr(img_u8).to(device)
    inp.requires_grad_()

    activation_zones: Dict[str, Any] = {}
    gradcam_overlays: Dict[str, str | None] = {}
    gradcam_uploads: Dict[str, Dict[str, Any]] = {}

    for idx, pname in enumerate(cls_model.pathologies):
        prob = classification.get(pname, 0.0)
        # Generate Grad-CAM for ALL pathologies (removed 0.3 threshold filter)
        # This allows visualization of all model activations regardless of confidence
        try:
            cfg  = get_optimal_gradcam_config(pname)
            cam  = _gradcam_layers[cfg["target_layer_name"]]


            # Ensure input is [1, C, H, W] for GradCAM/model
            gradcam_inp = inp
            # Remove batch dimension if present and keep channel
            if gradcam_inp.dim() == 4 and gradcam_inp.shape[0] == 1:
                gradcam_inp = gradcam_inp.squeeze(0)
            # If 2D, add channel
            if gradcam_inp.dim() == 2:
                gradcam_inp = gradcam_inp.unsqueeze(0)
            # If not channel-first, permute
            if gradcam_inp.dim() == 3 and gradcam_inp.shape[0] not in [1, 3]:
                gradcam_inp = gradcam_inp.permute(2, 0, 1)
            # Now ensure [1, C, H, W]
            if gradcam_inp.dim() == 3:
                gradcam_inp = gradcam_inp.unsqueeze(0)
            if gradcam_inp.dim() != 4:
                raise ValueError(f"GradCAM input tensor has invalid shape after all adjustments: {gradcam_inp.shape}")
            print(f"GradCAM input tensor shape for {pname}: {gradcam_inp.shape}")
            heat = cam.generate_heatmap(gradcam_inp, class_idx=idx)

            # rescale to original resolution
            heat = np.array(Image.fromarray(heat).resize((W, H), Image.BILINEAR))
            # create nice overlay PNG
            overlay = overlay_gradcam_with_contours(
                original_gray=np.stack([img_u8]*3, 2)/255.0,
                heatmap=heat,
                seg_mask=seg_mask_resized,
                seg_targets=seg_targets,
                allowed_classes=cfg["allowed_classes"],
                percentile=cfg["percentile"],
                alpha=cfg["alpha"],
                show_contours=True,
                show_labels=False
            )
            buf = overlay_to_bytesio(overlay)
            fname = f"gradcam_{pname.replace(' ','_')}_{uuid.uuid4().hex[:6]}.png"
            grad_path = _save_image_locally(buf, fname, study_path)
            gradcam_overlays[pname] = grad_path

            # Upload GradCAM overlay to storage
            gradcam_upload_info = await upload_bytesio_to_storage(
                buf, fname, f"full-analysis/{study_id}/gradcam"
            )
            gradcam_uploads[pname] = gradcam_upload_info
            
            if gradcam_upload_info["uploaded"]:
                print(f"📤 GradCAM overlay for {pname} uploaded: {gradcam_upload_info['url']}")
            else:
                print(f"⚠️  GradCAM overlay upload failed for {pname}: {gradcam_upload_info.get('reason', 'unknown')}")

            activation_zones[pname] = {
                "max_activation": float(heat.max()),
                "mean_activation": float(heat.mean()),
                "activation_area": float((heat > 0.5).sum()/heat.size),
                "confidence": float(prob)
            }
        except Exception as e:
            import traceback
            print(f"⚠️  GradCAM failed for {pname}: {e}")
            traceback.print_exc()
            activation_zones[pname] = {
                "max_activation": 0.0, "mean_activation": 0.0,
                "activation_area": 0.0, "confidence": float(prob)
            }
            gradcam_overlays[pname] = None
            gradcam_uploads[pname] = {"uploaded": False, "reason": str(e)}

    t_grad = time.time() - t2
    print(f"✅ GradCAM done in {t_grad:.3f}s; zones: {list(activation_zones)}")

    # 4️⃣ Gemini VLM ──────────────────────────────────────────────────
    print("4️⃣ Starting VLM report generation…")
    t3 = time.time()
    report: Dict[str, Any]
    t_vlm = 0.0
    try:
        if not vlm_generator:
            raise RuntimeError("VLM generator not available.")
        vlm_res = await asyncio.wait_for(
            vlm_generator.generate_comprehensive_report(
                image_data=raw,
                classification_results=classification,
                segmentation_results=segmentation,
                gradcam_results={
                    "activation_zones": activation_zones,
                    "total_pathologies_analyzed": len(activation_zones)
                }
            ), timeout=120
        )
        t_vlm = time.time() - t3

        if not vlm_res.success:
            raise RuntimeError(vlm_res.error_message or "unknown VLM error")

        report = {
            "clinical_impression":      vlm_res.clinical_impression,
            "detailed_findings":        vlm_res.detailed_findings,
            "recommendations":          vlm_res.recommendations,
            "image_quality_assessment": vlm_res.image_quality_assessment,
            "ai_analysis_integration":  vlm_res.ai_analysis_integration,
            "confidence_score":         float(vlm_res.confidence_score),
            "raw_vlm_response":         vlm_res.raw_response
        }
        print(f"✅ VLM report success in {t_vlm:.3f}s")
    except Exception as e:
        report = {"vlm_error": str(e)}
        print(f"❌ VLM report generation failed: {e}")

    # ── Final JSON ───────────────────────────────────────────────────
    total_time = time.time() - t_start
    print(f"🎉 Full pipeline completed in {total_time:.3f}s")

    return JSONResponse({
        "success": True,
        "metadata": {
            "establishment_id": establishment_id,
            "patient_id":       patient_id,
            "study_id":         study_id,
            "image_dimensions": [H, W],
            "original_image": upload_info
        },
        "classification": {
            "probabilities":           classification,
            "significant_pathologies": significant,
            "processing_time":         t_class
        },
        "segmentation": {
            **segmentation,
            "processing_time": t_seg
        },
        "gradcam": {
            "activation_zones": activation_zones,
            "pathologies_analyzed": len(activation_zones),
            "overlays": gradcam_overlays,
            "overlay_uploads": gradcam_uploads,
            "processing_time": t_grad
        },
        "report": report,
        "processing_summary": {
            "total_processing_time": total_time,
            "vlm_processing_time":   t_vlm,
            "ai_pipeline_time":      t_class + t_seg + t_grad,
            "timestamp":             time.time()
        }
    })

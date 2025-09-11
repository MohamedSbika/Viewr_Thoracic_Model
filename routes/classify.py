"""
api/routes/classify.py
======================

FastAPI route for chest-X-ray classification using the fp16 + TorchScript
DenseNet-121 wrapper in `models.classification`.

• Accepts 1‒N JPEG/PNG/DICOM files in a single request
• Streams each upload into memory (≤ 25 MB per file)
• Runs batched inference via `classify_batch`
• Returns list[dict] — one probability dict per image in request order
"""

from __future__ import annotations
from typing import List

import io
import uuid
import numpy as np
import skimage.io as skio
from fastapi import APIRouter, UploadFile, File, HTTPException, Form

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False

from models.classification import classify_batch, get_calibration, get_model

# ------------------------------------------------------------------
router = APIRouter(prefix="/predict", tags=["predict"])
MAX_SIZE_MB = 25
ALLOWED_MIME = {
    "image/jpeg", "image/png",
    "application/dicom", "image/dicom"
}

# ------------------------------------------------------------------
def _read_upload(upload: UploadFile, max_mb: int = MAX_SIZE_MB) -> np.ndarray:
    """Read upload into bytes -> numpy array, with size cap."""
    data = upload.file.read(max_mb * (1 << 20) + 1)
    if len(data) > max_mb * (1 << 20):
        raise HTTPException(413, f"{upload.filename} exceeds {max_mb} MB limit")
    
    try:
        # Check if it's a DICOM file
        if upload.content_type in ("application/dicom", "image/dicom") or upload.filename.lower().endswith('.dcm'):
            if not PYDICOM_AVAILABLE:
                raise HTTPException(400, "DICOM support not available - pydicom not installed")
            
            # Read DICOM using pydicom
            dicom_data = pydicom.dcmread(io.BytesIO(data))
            img = dicom_data.pixel_array
            
            # Convert to standard image format if needed
            if img.dtype != np.uint8:
                # Normalize to 0-255 range for uint8
                img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
        else:
            # Regular image file (JPEG, PNG, etc.)
            img = skio.imread(io.BytesIO(data))
            
    except Exception as exc:
        raise HTTPException(400, f"{upload.filename}: cannot read image ({exc})")
    
    return img

# ------------------------------------------------------------------
@router.post(
    "/classification",
    summary="DenseNet-121 inference (18 raw probabilities)",
    response_description="List of probability dicts in request order",
)
async def classification_endpoint(
    files: List[UploadFile] = File(..., description="1‒N JPEG/PNG/DICOM CXRs"),
    establishment_id: str = Form("", description="Establishment identifier (auto-generated if empty)"),
    patient_id: str = Form("", description="Patient identifier (auto-generated if empty)"),
    study_id: str = Form("", description="Study identifier (auto-generated if empty)")
):
    # ------------ auto-generate IDs if not provided -------------
    if not establishment_id or establishment_id.strip() == "":
        establishment_id = f"EST_{uuid.uuid4().hex[:8].upper()}"
    if not patient_id or patient_id.strip() == "":
        patient_id = f"PAT_{uuid.uuid4().hex[:8].upper()}"
    if not study_id or study_id.strip() == "":
        study_id = f"STU_{uuid.uuid4().hex[:8].upper()}"

    # ------------ validation -------------------------------------
    if not files:
        raise HTTPException(400, "No files uploaded")
    for f in files:
        if f.content_type not in ALLOWED_MIME:
            raise HTTPException(400, f"{f.filename}: unsupported MIME {f.content_type}")

    # ------------ read + batch-classify --------------------------
    imgs_np = [_read_upload(f) for f in files]          # list[np.ndarray]
    results = classify_batch(imgs_np)                   # list[dict[str,float]]
    # Obtain PPV80 thresholds (apply to UNCALIBRATED probabilities per official logic)
    try:
        calibration = get_calibration()
        model = get_model()
        pathologies = list(model.pathologies)
        ppv80_thresholds = calibration.ppv80_thresholds.cpu().numpy().tolist()
    except Exception as exc:
        raise HTTPException(500, f"Failed to load calibration/model: {exc}")

    # Build detailed prediction objects (probability, ppv80 threshold, label)
    detailed_predictions = []
    for probs_dict in results:
        detailed = {}
        for cls, thr in zip(pathologies, ppv80_thresholds):
            prob = float(probs_dict.get(cls, float('nan')))
            if thr is None or (isinstance(thr, float) and np.isnan(thr)):
                label = None
                thr_out = None
            else:
                thr_out = float(thr)
                label = "positive" if prob > thr else "negative"
            detailed[cls] = {
                "probability": prob,
                "ppv80_threshold": thr_out,
                "label": label
            }
        detailed_predictions.append(detailed)

    return {
        "predictions": detailed_predictions,
        "metadata": {
            "establishment_id": establishment_id,
            "patient_id": patient_id,
            "study_id": study_id,
            "num_images": len(files),
            "threshold_type": "ppv80"
        }
    }

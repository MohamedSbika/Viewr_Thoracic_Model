"""
VLM Report Generation API Route
===============================

API endpoint for comprehensive chest X-ray report generation using Gemini 2.5 Pro
with integration of classification, segmentation, and GradCAM results.
"""

import asyncio
import logging
import time
import io
import os
from typing import Dict, Any

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import torchxrayvision as xrv

from models.preprocessing import preprocess_cxr
from models.classification import classify_image, get_model as get_cls_model
from models.segmentation import segment_anatomy, get_model as get_seg_model
from models.gradcam import GradCAMWrapper
from models.report_generation import create_report_generator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/vlm", tags=["vlm-report"])

ALLOWED_TYPES = {"image/jpeg", "image/png"}

# ──────────────────────────────────────────────────────────────
# Initialize models once
# ──────────────────────────────────────────────────────────────
cls_model = get_cls_model()
seg_model = get_seg_model()
gradcam = GradCAMWrapper(cls_model, cls_model.features.denseblock4)
pathologies = cls_model.pathologies

# Initialize VLM Report Generator
GEMINI_API_KEY = "AIzaSyBgh-m_V9q6JJmhDxJPrNj1rEB-MtqeEWw"
try:
    vlm_generator = create_report_generator(GEMINI_API_KEY)
    logger.info("✅ VLM Report Generator initialized with Gemini 2.5 Pro")
except Exception as e:
    logger.error(f"❌ VLM Report Generator initialization failed: {e}")
    vlm_generator = None

# ──────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────

def prepare_classification_results(img_u8: np.ndarray) -> Dict[str, float]:
    """Run classification and return results"""
    probs_np = classify_image(img_u8)
    return {k: float(v) for k, v in probs_np.items()}

def prepare_segmentation_results(img_u8: np.ndarray) -> Dict[str, Any]:
    """Run segmentation and return results"""
    norm = xrv.datasets.normalize(img_u8, maxval=255)
    seg_mask_512, _, seg_targets = segment_anatomy(norm)
    
    # Calculate coverage
    total_px = seg_mask_512.size
    coverage = {
        seg_targets[i]: round(int((seg_mask_512 == i).sum()) / total_px * 100, 1)
        for i in range(len(seg_targets)) if (seg_mask_512 == i).any()
    }
    
    return {
        "coverage_percent": coverage,
        "mask_shape": seg_mask_512.shape,
        "anatomical_classes": seg_targets,
        "total_pixels": total_px
    }

def prepare_gradcam_results(img_u8: np.ndarray, classification_results: Dict[str, float]) -> Dict[str, Any]:
    """Run GradCAM analysis and return activation zones"""
    
    input_tensor = preprocess_cxr(img_u8).to(next(cls_model.parameters()).device)
    input_tensor.requires_grad = True
    
    activation_zones = {}
    
    # Generate GradCAM for significant pathologies (>30% probability)
    for idx, pname in enumerate(pathologies):
        if classification_results.get(pname, 0) > 0.3:
            try:
                heat = gradcam.generate_heatmap(input_tensor, class_idx=idx)
                
                # Calculate activation statistics
                activation_zones[pname] = {
                    "max_activation": float(heat.max()),
                    "mean_activation": float(heat.mean()),
                    "activation_area": float((heat > 0.5).sum() / heat.size),
                    "confidence": classification_results.get(pname, 0)
                }
            except Exception as e:
                logger.warning(f"GradCAM failed for {pname}: {e}")
                activation_zones[pname] = {
                    "max_activation": 0.0,
                    "mean_activation": 0.0,
                    "activation_area": 0.0,
                    "confidence": classification_results.get(pname, 0)
                }
    
    return {
        "activation_zones": activation_zones,
        "total_pathologies_analyzed": len(activation_zones)
    }

# ──────────────────────────────────────────────────────────────
# API Routes
# ──────────────────────────────────────────────────────────────

@router.post("/report")
async def generate_report(file: UploadFile = File(...)):
    """
    Generate comprehensive chest X-ray report using Gemini 2.5 Pro VLM
    
    This endpoint:
    1. Processes the uploaded chest X-ray image
    2. Runs AI classification to detect pathologies
    3. Performs anatomical segmentation
    4. Generates GradCAM activation maps
    5. Sends all results + image to Gemini 2.5 Pro for comprehensive report
    
    Returns:
        Comprehensive structured medical report with findings and recommendations
    """
    
    if not vlm_generator:
        raise HTTPException(
            status_code=503, 
            detail="VLM Report Generator not available. Check Gemini API configuration."
        )
    
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Only JPEG and PNG images are supported")
    
    start_time = time.time()
    
    try:
        # Read and validate image
        raw_data = await file.read()
        
        try:
            pil_image = Image.open(io.BytesIO(raw_data)).convert("L")
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid image data")
        
        img_u8 = np.array(pil_image).astype(np.uint8)
        
        logger.info(f"📸 Processing image: {img_u8.shape}")
        
        # ========== STEP 1: AI Classification ==========
        logger.info("1️⃣ Running AI classification...")
        classification_start = time.time()
        classification_results = prepare_classification_results(img_u8)
        classification_time = time.time() - classification_start
        
        significant_pathologies = [
            pname for pname, prob in classification_results.items() if prob > 0.3
        ]
        logger.info(f"   Found {len(significant_pathologies)} significant pathologies")
        
        # ========== STEP 2: Anatomical Segmentation ==========
        logger.info("2️⃣ Running anatomical segmentation...")
        segmentation_start = time.time()
        segmentation_results = prepare_segmentation_results(img_u8)
        segmentation_time = time.time() - segmentation_start
        
        logger.info(f"   Segmented {len(segmentation_results['anatomical_classes'])} anatomical regions")
        
        # ========== STEP 3: GradCAM Analysis ==========
        logger.info("3️⃣ Running GradCAM analysis...")
        gradcam_start = time.time()
        gradcam_results = prepare_gradcam_results(img_u8, classification_results)
        gradcam_time = time.time() - gradcam_start
        
        logger.info(f"   Generated activation maps for {gradcam_results['total_pathologies_analyzed']} pathologies")
        
        # ========== STEP 4: VLM Report Generation ==========
        logger.info("4️⃣ Generating comprehensive report with Gemini 2.5 Pro...")
        vlm_start = time.time()
        
        vlm_result = await vlm_generator.generate_comprehensive_report(
            image_data=raw_data,
            classification_results=classification_results,
            segmentation_results=segmentation_results,
            gradcam_results=gradcam_results
        )
        
        vlm_time = time.time() - vlm_start
        total_time = time.time() - start_time
        
        if not vlm_result.success:
            logger.error(f"VLM report generation failed: {vlm_result.error_message}")
            raise HTTPException(
                status_code=500, 
                detail=f"VLM report generation failed: {vlm_result.error_message}"
            )
        
        logger.info("✅ Comprehensive report generated successfully")
        
        # ========== STEP 5: Compile Response ==========
        response = {
            "success": True,
            "report": {
                "clinical_impression": vlm_result.clinical_impression,
                "detailed_findings": vlm_result.detailed_findings,
                "recommendations": vlm_result.recommendations,
                "image_quality_assessment": vlm_result.image_quality_assessment,
                "ai_analysis_integration": vlm_result.ai_analysis_integration,
                "confidence_score": vlm_result.confidence_score
            },
            "ai_pipeline_results": {
                "classification": {
                    "probabilities": classification_results,
                    "significant_pathologies": significant_pathologies,
                    "processing_time": classification_time
                },
                "segmentation": {
                    "anatomical_coverage": segmentation_results["coverage_percent"],
                    "regions_identified": len(segmentation_results["anatomical_classes"]),
                    "processing_time": segmentation_time
                },
                "gradcam": {
                    "activation_zones": gradcam_results["activation_zones"],
                    "pathologies_analyzed": gradcam_results["total_pathologies_analyzed"],
                    "processing_time": gradcam_time
                }
            },
            "processing_summary": {
                "total_processing_time": total_time,
                "vlm_processing_time": vlm_time,
                "ai_pipeline_time": classification_time + segmentation_time + gradcam_time,
                "image_dimensions": img_u8.shape,
                "model_used": "gemini-2.5-pro",
                "timestamp": time.time()
            },
            "raw_vlm_response": vlm_result.raw_response if vlm_result.raw_response else None
        }
        
        logger.info(f"🎉 Complete pipeline finished in {total_time:.2f}s")
        
        return JSONResponse(response)
        
    except HTTPException:
        raise
    except Exception as e:
        total_time = time.time() - start_time
        logger.error(f"❌ VLM report generation pipeline failed: {e}")
        
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e),
                "processing_time": total_time,
                "message": "Comprehensive report generation failed"
            }
        )

@router.get("/health")
async def vlm_health_check():
    """Health check for VLM report generation service"""
    
    if not vlm_generator:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "message": "VLM Report Generator not initialized",
                "gemini_available": False
            }
        )
    
    return JSONResponse({
        "status": "healthy",
        "message": "VLM Report Generation service is operational",
        "model": "gemini-2.5-pro",
        "gemini_available": True,
        "capabilities": [
            "Comprehensive chest X-ray analysis",
            "AI pipeline integration",
            "Clinical report generation",
            "Multi-modal analysis"
        ]
    })

@router.get("/info")
async def vlm_service_info():
    """Get information about the VLM report generation service"""
    
    return JSONResponse({
        "service": "VLM Chest X-ray Report Generation",
        "model": "gemini-2.5-pro",
        "provider": "Google Gemini",
        "version": "1.0.0",
        "features": {
            "ai_integration": True,
            "classification_analysis": True,
            "segmentation_analysis": True,
            "gradcam_analysis": True,
            "comprehensive_reporting": True,
            "clinical_recommendations": True
        },
        "input_requirements": {
            "image_formats": ["JPEG", "PNG"],
            "max_file_size": "10MB",
            "required_content": "Chest X-ray image"
        },
        "output_format": {
            "clinical_impression": "Primary diagnosis and assessment",
            "detailed_findings": "Structured pathology findings",
            "recommendations": "Clinical recommendations",
            "ai_integration": "AI analysis correlation",
            "confidence_scores": "Assessment confidence levels"
        },
        "processing_pipeline": [
            "Image preprocessing and validation",
            "AI classification (18 pathologies)",
            "Anatomical segmentation",
            "GradCAM activation mapping",
            "Gemini 2.5 Pro comprehensive analysis",
            "Structured report generation"
        ]
    })

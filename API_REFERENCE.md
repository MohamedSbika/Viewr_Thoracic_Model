# 🚀 API Reference Documentation

## Overview

The Chest X-Ray AI Analysis API is a FastAPI-based service that provides comprehensive medical imaging analysis capabilities. The API offers multiple endpoints for classification, segmentation, explainable AI visualization, and automated reporting.


## 📋 API Information

- **Base URL**: `http://localhost:8000`
- **API Version**: `v0.1.0`
- **Framework**: FastAPI
- **Documentation**: Available at `/docs` (Swagger UI) and `/redoc`

## 🏗️ Architecture

```
FastAPI Application (main.py)
├── CORS Middleware (Cross-Origin Resource Sharing)
├── Route Modules
│   ├── classify.py      # Multi-label pathology classification
│   ├── segment.py       # Anatomical region segmentation  
│   ├── gradcam.py       # GradCAM visualization generation
│   ├── full.py          # Complete analysis pipeline
│   └── upload.py        # File upload handling
└── Health Check Endpoints
```

## 📁 Route Structure

```
routes/
├── classify.py      # /predict/classification endpoints
├── segment.py       # /predict/segmentation endpoints
├── gradcam.py       # /predict/gradcam endpoints
├── full.py          # /predict/full-analysis endpoints
├── upload.py        # /upload endpoints
└── __pycache__/     # Compiled Python modules
```

## 🔗 Available Endpoints

### Health Check Endpoints

#### `GET /`
**Description**: Root endpoint welcome message

**Response**:
```json
{
  "message": "Welcome to the Chest X-Ray AI Analysis API"
}
```

#### `GET /ping`
**Description**: Simple liveness probe for health monitoring

**Response**:
```json
{
  "msg": "pong"
}
```

### Core Analysis Endpoints

#### `POST /predict/classification`
**Description**: Multi-label pathology classification using TorchXRayVision DenseNet-121

**Module**: `routes/classify.py`

**Request**:
- **Content-Type**: `multipart/form-data`
- **Body**: 
  - `file`: Image file (JPEG, PNG, DICOM)

**Response**:
```json
{
  "predictions": [
    {
      "Atelectasis": {
        "probability": 0.6330674290657043,
        "ppv80_threshold": 0.7271524667739868,
        "label": "negative"
      },
      "Consolidation": {
        "probability": 0.6232728958129883,
        "ppv80_threshold": 0.8885005116462708,
        "label": "negative"
      },
      "Infiltration": {
        "probability": 0.628322958946228,
        "ppv80_threshold": 0.9249394536018372,
        "label": "negative"
      },
      "Pneumothorax": {
        "probability": 0.5672733783721924,
        "ppv80_threshold": 0.6527224183082581,
        "label": "negative"
      },
      "Edema": {
        "probability": 0.5124266147613525,
        "ppv80_threshold": 0.6870773434638977,
        "label": "negative"
      },
      "Emphysema": {
        "probability": 0.6259628534317017,
        "ppv80_threshold": 0.4612719714641571,
        "label": "positive"
      },
      "Fibrosis": {
        "probability": 0.6315381526947021,
        "ppv80_threshold": 0.7272053956985474,
        "label": "negative"
      },
      "Effusion": {
        "probability": 0.6114894151687622,
        "ppv80_threshold": 0.612734317779541,
        "label": "negative"
      },
      "Pneumonia": {
        "probability": 0.5025652647018433,
        "ppv80_threshold": 0.9878491759300232,
        "label": "negative"
      },
      "Pleural_Thickening": {
        "probability": 0.6222750544548035,
        "ppv80_threshold": 0.6197969317436218,
        "label": "positive"
      },
      "Cardiomegaly": {
        "probability": 0.6266063451766968,
        "ppv80_threshold": 0.663098156452179,
        "label": "negative"
      },
      "Nodule": {
        "probability": 0.6327903270721436,
        "ppv80_threshold": 0.7853459119796753,
        "label": "negative"
      },
      "Mass": {
        "probability": 0.6304989457130432,
        "ppv80_threshold": 0.9306610226631165,
        "label": "negative"
      },
      "Hernia": {
        "probability": 0.5221865177154541,
        "ppv80_threshold": 0.9364534616470337,
        "label": "negative"
      },
      "Lung Lesion": {
        "probability": 0.5086987018585205,
        "ppv80_threshold": 0.6788557767868042,
        "label": "negative"
      },
      "Fracture": {
        "probability": 0.6297301054000854,
        "ppv80_threshold": 0.6547198295593262,
        "label": "negative"
      },
      "Lung Opacity": {
        "probability": 0.6600106358528137,
        "ppv80_threshold": 0.6161452531814575,
        "label": "positive"
      },
      "Enlarged Cardiomediastinum": {
        "probability": 0.5655984282493591,
        "ppv80_threshold": 0.8489875793457031,
        "label": "negative"
      }
    }
  ],
  "metadata": {
    "establishment_id": "EST_DBD6D344",
    "patient_id": "PAT_2B3232CD",
    "study_id": "STU_3E50CEDF",
    "num_images": 1,
    "threshold_type": "ppv80"
  }
}
```

**Response Details**:

- **predictions**: Array containing pathology analysis results
  - **[pathology_name]**: Object for each of the 18 pathologies
    - **probability**: Raw model output probability (0.0-1.0)
    - **ppv80_threshold**: Calibrated threshold for 80% positive predictive value
    - **label**: Binary classification result ("positive" or "negative")

- **metadata**: Analysis metadata
  - **establishment_id**: Unique establishment identifier
  - **patient_id**: Anonymized patient identifier  
  - **study_id**: Unique study identifier
  - **num_images**: Number of images processed (typically 1)
  - **threshold_type**: Calibration method used ("ppv80")

**Supported Pathologies** (18 total):
1. Atelectasis
2. Consolidation  
3. Infiltration
4. Pneumothorax
5. Edema
6. Emphysema
7. Fibrosis
8. Effusion
9. Pneumonia
10. Pleural_Thickening
11. Cardiomegaly
12. Nodule
13. Mass
14. Hernia
15. Lung Lesion
16. Fracture
17. Lung Opacity
18. Enlarged Cardiomediastinum

**Calibration System**:
- **PPV80 Threshold**: Calibrated to achieve 80% Positive Predictive Value
- **Binary Labels**: Determined by comparing probability to PPV80 threshold
- **Clinical Significance**: Optimized for clinical decision-making with reduced false positives

#### `POST /predict/segmentation`
**Description**: Anatomical region segmentation using PSPNet

**Module**: `routes/segment.py`

**Request**:
- **Content-Type**: `multipart/form-data`
- **Body**: 
  - `file`: Image file (JPEG, PNG, DICOM)

**Response**:
```json
{
  "establishment_id": "EST_483F015A",
  "patient_id": "PAT_694A80BB",
  "study_id": "STU_8B344EE9",
  "study_path": "patients/PAT_694A80BB/studies/STU_8B344EE9",
  "original_image": "/tmp/cxr-ai-outputs/patients/PAT_694A80BB/studies/STU_8B344EE9/original_00000002_000.png",
  "masks": {
    "Left Lung": "/tmp/cxr-ai-outputs/patients/PAT_694A80BB/studies/STU_8B344EE9/segmentation_mask_Left_Lung_93b93efb-7df3-4b7e-96ca-97dfa32ab750.png",
    "Right Lung": "/tmp/cxr-ai-outputs/patients/PAT_694A80BB/studies/STU_8B344EE9/segmentation_mask_Right_Lung_83cc4449-fdc1-46e1-9690-8b2914c4f84f.png",
    "Heart": "/tmp/cxr-ai-outputs/patients/PAT_694A80BB/studies/STU_8B344EE9/segmentation_mask_Heart_c1d31bcc-c4f6-4f79-8fc8-e86c55a1a4ee.png"
  },
  "overlay": "/tmp/cxr-ai-outputs/patients/PAT_694A80BB/studies/STU_8B344EE9/segmentation_overlay_a86e93f6-5395-47e7-8285-fbd4dae7d357.png",
  "coverage_percent": {
    "Left Lung": 18.43,
    "Right Lung": 17.9,
    "Heart": 7.2
  },
  "quality_metrics": {
    "Left Lung": {
      "mean_confidence": 0.815,
      "max_confidence": 1,
      "coverage_pixels": 48337,
      "quality_score": 0.907
    },
    "Right Lung": {
      "mean_confidence": 0.824,
      "max_confidence": 1,
      "coverage_pixels": 46932,
      "quality_score": 0.912
    },
    "Heart": {
      "mean_confidence": 0.693,
      "max_confidence": 1,
      "coverage_pixels": 18888,
      "quality_score": 0.846
    }
  },
  "overall_quality_score": 0.888,
  "quality_level": "High",
  "total_anatomical_regions": 14,
  "segmented_regions": [
    "Left Lung",
    "Right Lung",
    "Heart"
  ],
  "model_version": "xrv.baseline_models.chestx_det.PSPNet_Enhanced",
  "inference_ms": 3887,
  "minio_configured": false,
  "return_format": "local_file_url",
  "original_size": {
    "width": 1024,
    "height": 1024
  },
  "display_size": {
    "width": 1024,
    "height": 1024
  },
  "size_preservation": {
    "size_preserved": true
  }
}
```

**Response Details**:

- **Patient & Study Metadata**:
  - **establishment_id**: Unique medical establishment identifier
  - **patient_id**: Anonymized patient identifier
  - **study_id**: Unique study session identifier
  - **study_path**: Organized file storage path structure

- **File Outputs**:
  - **original_image**: Path to processed original image
  - **masks**: Individual segmentation masks for each detected region
    - Each mask is saved as a separate PNG file with UUID
  - **overlay**: Combined visualization overlay showing all segmented regions

- **Anatomical Coverage Analysis**:
  - **coverage_percent**: Percentage of image area covered by each anatomical region
  - **segmented_regions**: List of successfully identified anatomical structures
  - **total_anatomical_regions**: Total possible regions (14 anatomical structures)

- **Quality Assessment**:
  - **quality_metrics**: Detailed confidence metrics for each region
    - **mean_confidence**: Average segmentation confidence (0.0-1.0)
    - **max_confidence**: Peak confidence score
    - **coverage_pixels**: Number of pixels in segmented region
    - **quality_score**: Overall quality assessment for the region
  - **overall_quality_score**: Combined quality score for entire segmentation
  - **quality_level**: Human-readable quality assessment ("High", "Medium", "Low")

- **Technical Metadata**:
  - **model_version**: Specific PSPNet model variant used
  - **inference_ms**: Processing time in milliseconds
  - **minio_configured**: Cloud storage configuration status
  - **return_format**: Output format type ("local_file_url")

- **Image Processing Details**:
  - **original_size**: Input image dimensions
  - **display_size**: Output image dimensions
  - **size_preservation**: Whether original dimensions were maintained

**Supported Anatomical Regions** (14 total):
1. Left Clavicle
2. Right Clavicle
3. Left Scapula
4. Right Scapula
5. Left Lung
6. Right Lung
7. Left Hilus Pulmonis
8. Right Hilus Pulmonis
9. Heart
10. Aorta
11. Facies Diaphragmatica
12. Mediastinum
13. Weasand
14. Spine

**File Management System**:
- **Structured Storage**: Organized by patient/study hierarchy
- **UUID File Names**: Unique identifiers for each mask file
- **PNG Format**: High-quality lossless image format
- **Local File URLs**: Direct file system paths for easy access

**Quality Scoring System**:
- **0.9-1.0**: Excellent segmentation quality
- **0.8-0.9**: High quality segmentation
- **0.7-0.8**: Good quality segmentation
- **0.6-0.7**: Acceptable quality
- **<0.6**: Poor quality (may need manual review)

#### `POST /predict/gradcam`
**Description**: Generate GradCAM heatmaps for explainable AI

**Module**: `routes/gradcam.py`

**Request**:
- **Content-Type**: `multipart/form-data`
- **Body**: 
  - `file`: Image file (JPEG, PNG, DICOM)
  - `pathology` (optional): Target pathology for visualization
  - `layer_name` (optional): Specific model layer for GradCAM

**Response**:
```json
{
  "establishment_id": "EST_7C18031D",
  "patient_id": "PAT_228F7BE2",
  "study_id": "STU_7CDF8677",
  "study_path": "patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam",
  "probabilities": {
    "Atelectasis": 0.6330674290657043,
    "Consolidation": 0.6232728958129883,
    "Infiltration": 0.628322958946228,
    "Pneumothorax": 0.5672733783721924,
    "Edema": 0.5124266147613525,
    "Emphysema": 0.6259628534317017,
    "Fibrosis": 0.6315381526947021,
    "Effusion": 0.6114894151687622,
    "Pneumonia": 0.5025652647018433,
    "Pleural_Thickening": 0.6222750544548035,
    "Cardiomegaly": 0.6266063451766968,
    "Nodule": 0.6327903270721436,
    "Mass": 0.6304989457130432,
    "Hernia": 0.5221865177154541,
    "Lung Lesion": 0.5086987018585205,
    "Fracture": 0.6297301054000854,
    "Lung Opacity": 0.6600106358528137,
    "Enlarged Cardiomediastinum": 0.5655984282493591
  },
  "activation_zones": {
    "Atelectasis": "Left Lung",
    "Consolidation": "Left Lung",
    "Infiltration": "Left Lung",
    "Pneumothorax": "Facies Diaphragmatica",
    "Edema": "Left Lung",
    "Emphysema": "Left Lung",
    "Fibrosis": "Right Lung",
    "Effusion": "Facies Diaphragmatica",
    "Pneumonia": "Left Lung",
    "Pleural_Thickening": "Facies Diaphragmatica",
    "Cardiomegaly": "Mediastinum",
    "Nodule": "Left Lung",
    "Mass": "Right Lung",
    "Hernia": "Facies Diaphragmatica",
    "Lung Lesion": "Left Lung",
    "Fracture": "Left Clavicle",
    "Lung Opacity": "Right Lung",
    "Enlarged Cardiomediastinum": "Mediastinum"
  },
  "overlays": {
    "Atelectasis": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Atelectasis_0db6c96d.png",
    "Consolidation": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Consolidation_ac857124.png",
    "Infiltration": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Infiltration_8203e1c8.png",
    "Pneumothorax": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Pneumothorax_af3f72bb.png",
    "Edema": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Edema_8af74e7e.png",
    "Emphysema": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Emphysema_e05ffd29.png",
    "Fibrosis": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Fibrosis_75c85bb3.png",
    "Effusion": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Effusion_68efb2ae.png",
    "Pneumonia": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Pneumonia_3c0fc2ea.png",
    "Pleural_Thickening": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Pleural_Thickening_1e89a82e.png",
    "Cardiomegaly": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Cardiomegaly_7814a315.png",
    "Nodule": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Nodule_2a93036c.png",
    "Mass": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Mass_03cbbdc9.png",
    "Hernia": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Hernia_12569ae2.png",
    "Lung Lesion": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Lung_Lesion_55d267a5.png",
    "Fracture": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Fracture_9777aca2.png",
    "Lung Opacity": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Lung_Opacity_b5513fcb.png",
    "Enlarged Cardiomediastinum": "/tmp/cxr-ai-outputs/patients/PAT_228F7BE2/studies/STU_7CDF8677/gradcam/gradcam_Enlarged_Cardiomediastinum_b9bf1683.png"
  },
  "detailed_zones": {
    "Pneumothorax": {
      "Left Lung": {
        "average_activation": 0.2769480347633362,
        "peak_activation": 0.7476935982704163,
        "coverage_percentage": 99.60242994815687,
        "total_activation": 34830.0859375
      },
      "Right Lung": {
        "average_activation": 0.23450687527656555,
        "peak_activation": 0.6789553165435791,
        "coverage_percentage": 100,
        "total_activation": 36133.765625
      },
      "Facies Diaphragmatica": {
        "average_activation": 0.2738683223724365,
        "peak_activation": 0.6986275315284729,
        "coverage_percentage": 100,
        "total_activation": 61082.49609375
      }
    },
    "Cardiomegaly": {
      "Heart": {
        "average_activation": 0,
        "peak_activation": 0,
        "coverage_percentage": 0,
        "total_activation": 0
      },
      "Mediastinum": {
        "average_activation": 0.2044939398765564,
        "peak_activation": 0.9996433258056641,
        "coverage_percentage": 36.77032661570535,
        "total_activation": 18833.07421875
      }
    }
    // ... detailed zones for all 18 pathologies
  },
  "clinical_metrics": {
    "Pneumothorax": {
      "anatomical_relevance": 0.5166081314784375,
      "primary_focus": 0.23464606553792253,
      "coverage_efficiency": 0.1311018256047461,
      "clinical_confidence": "medium"
    },
    "Edema": {
      "anatomical_relevance": 0.8817661904483269,
      "primary_focus": 0.09551662413230139,
      "coverage_efficiency": 0.28012461806734007,
      "clinical_confidence": "high"
    },
    "Cardiomegaly": {
      "anatomical_relevance": 0.25400211619829466,
      "primary_focus": 0.11497041792067543,
      "coverage_efficiency": 0.06397712492611389,
      "clinical_confidence": "low"
    }
    // ... clinical metrics for all 18 pathologies
  },
  "system_info": {
    "version": "enhanced_v2.2",
    "optimization_status": "clinical_validated",
    "total_pathologies_processed": 18,
    "segmentation_regions": 14,
    "storage_mode": "local_filesystem",
    "anatomical_contours": true,
    "anatomical_labels": true,
    "visualization_features": {
      "gradcam_heatmap": true,
      "anatomical_contours": true,
      "anatomical_labels": true,
      "pathology_specific_targeting": true
    }
  },
  "focus_pathology": "string"
}
```

**Response Details**:

- **Patient & Study Metadata**:
  - **establishment_id**: Unique medical establishment identifier
  - **patient_id**: Anonymized patient identifier
  - **study_id**: Unique study session identifier
  - **study_path**: Organized storage path for GradCAM outputs

- **Classification Integration**:
  - **probabilities**: Raw model probabilities for all 18 pathologies (0.0-1.0)
  - **activation_zones**: Primary anatomical region of maximum activation for each pathology

- **Visualization Outputs**:
  - **overlays**: File paths to GradCAM heatmap overlays for each pathology
    - Each overlay saved as PNG with unique identifier
    - Anatomically-constrained visualizations

- **Detailed Activation Analysis**:
  - **detailed_zones**: Comprehensive activation metrics per anatomical region
    - **average_activation**: Mean activation strength within region
    - **peak_activation**: Maximum activation value in region
    - **coverage_percentage**: Percentage of region showing activation
    - **total_activation**: Cumulative activation across all pixels

- **Clinical Assessment Metrics**:
  - **clinical_metrics**: Clinical relevance scoring for each pathology
    - **anatomical_relevance**: How well activation aligns with expected anatomy (0.0-1.0)
    - **primary_focus**: Concentration of activation in primary regions
    - **coverage_efficiency**: Balance between activation strength and coverage
    - **clinical_confidence**: Categorical confidence ("low", "medium", "high")

- **System Information**:
  - **version**: GradCAM system version ("enhanced_v2.2")
  - **optimization_status**: Clinical validation status
  - **total_pathologies_processed**: Number of pathologies analyzed (18)
  - **segmentation_regions**: Number of anatomical regions (14)
  - **visualization_features**: Available enhancement features

**Anatomical Targeting**:
- **Pathology-Specific Zones**: Each pathology targets clinically relevant anatomical regions
- **Multi-Region Analysis**: Single pathology may activate across multiple anatomical structures
- **Zero Activation Handling**: Regions with no activation properly reported (0 values)

**Clinical Confidence Levels**:
- **High (0.7-1.0)**: Strong anatomical relevance and focused activation
- **Medium (0.4-0.7)**: Moderate anatomical alignment with reasonable focus
- **Low (0.0-0.4)**: Weak anatomical relevance or diffuse activation patterns

**File Management**:
- **Structured Storage**: Organized by patient/study/gradcam hierarchy
- **UUID Naming**: Unique identifiers for each pathology overlay
- **PNG Format**: High-quality visualization format
- **Anatomical Enhancement**: Contours and labels integrated

**Advanced Features**:
- **Multi-Pathology Analysis**: All 18 pathologies processed simultaneously
- **Anatomical Constraints**: Activations filtered by relevant anatomical regions
- **Clinical Validation**: Metrics designed for clinical decision support
- **Quality Assessment**: Automated confidence scoring for clinical use

#### `POST /predict/full-analysis`
**Description**: Complete chest X-ray analysis pipeline combining all models

**Module**: `routes/full.py`

**Request**:
- **Content-Type**: `multipart/form-data`
- **Body**: 
  - `file`: Image file (JPEG, PNG, DICOM)
  - `include_gradcam` (optional): Boolean to include GradCAM analysis
  - `include_report` (optional): Boolean to generate medical report

**Response**:
```json
{
  "success": true,
  "metadata": {
    "establishment_id": "EST_931FAE28",
    "patient_id": "PAT_96B81382",
    "study_id": "STU_E544CA44",
    "image_dimensions": [1024, 1024],
    "original_image": {
      "uploaded": true,
      "filename": "00000001_000.png",
      "size_bytes": 457171,
      "url": "https://prodelo.s3.amazonaws.com/full-analysis/STU_E544CA44/fae04ed8-8625-4d93-ab0b-94b621c0c197.png",
      "key": "full-analysis/STU_E544CA44/fae04ed8-8625-4d93-ab0b-94b621c0c197.png"
    }
  },
  "classification": {
    "probabilities": {
      "Atelectasis": 0.6237590909004211,
      "Consolidation": 0.5763642191886902,
      "Infiltration": 0.6278549432754517,
      "Pneumothorax": 0.5783740878105164,
      "Edema": 0.5476782917976379,
      "Emphysema": 0.623205304145813,
      "Fibrosis": 0.6322149038314819,
      "Effusion": 0.5970585346221924,
      "Pneumonia": 0.5366494059562683,
      "Pleural_Thickening": 0.62497878074646,
      "Cardiomegaly": 0.6477869153022766,
      "Nodule": 0.6245392560958862,
      "Mass": 0.6050073504447937,
      "Hernia": 0.5033813714981079,
      "Lung Lesion": 0.5516191720962524,
      "Fracture": 0.5716249942779541,
      "Lung Opacity": 0.5969744920730591,
      "Enlarged Cardiomediastinum": 0.6069396138191223
    },
    "significant_pathologies": [
      "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax",
      "Edema", "Emphysema", "Fibrosis", "Effusion", "Pneumonia",
      "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia",
      "Lung Lesion", "Fracture", "Lung Opacity", "Enlarged Cardiomediastinum"
    ],
    "processing_time": 0.3883070945739746
  },
  "segmentation": {
    "coverage_percent": {
      "Left Clavicle": 0.5,
      "Right Clavicle": 0.5,
      "Left Scapula": 1.5,
      "Right Scapula": 1.4,
      "Left Lung": 4.1,
      "Right Lung": 4.0,
      "Left Hilus Pulmonis": 0.3,
      "Right Hilus Pulmonis": 0.4,
      "Heart": 2.6,
      "Aorta": 0.3,
      "Facies Diaphragmatica": 5.4,
      "Mediastinum": 1.3,
      "Weasand": 0.8,
      "Spine": 3.1
    },
    "mask_shape": [512, 512],
    "anatomical_classes": [
      "Left Clavicle", "Right Clavicle", "Left Scapula", "Right Scapula",
      "Left Lung", "Right Lung", "Left Hilus Pulmonis", "Right Hilus Pulmonis",
      "Heart", "Aorta", "Facies Diaphragmatica", "Mediastinum", "Weasand", "Spine"
    ],
    "overlay": "/tmp/cxr-ai-outputs/patients/PAT_96B81382/studies/STU_E544CA44/full/segmentation_overlay_0a7fb6a7.png",
    "overlay_upload": {
      "uploaded": true,
      "filename": "segmentation_overlay_0a7fb6a7.png",
      "size_bytes": 688243,
      "url": "https://prodelo.s3.amazonaws.com/full-analysis/STU_E544CA44/segmentation/ee787677-5f51-455d-9718-8be3b57e76b7.png",
      "key": "full-analysis/STU_E544CA44/segmentation/ee787677-5f51-455d-9718-8be3b57e76b7.png"
    },
    "individual_segment_uploads": {
      "Left Clavicle": {
        "uploaded": true,
        "filename": "segment_left_clavicle_6c6501d1.png",
        "size_bytes": 652246,
        "url": "https://prodelo.s3.amazonaws.com/full-analysis/STU_E544CA44/segments/02563e3a-fe55-4b10-941e-ae3ef4713d48.png",
        "key": "full-analysis/STU_E544CA44/segments/02563e3a-fe55-4b10-941e-ae3ef4713d48.png"
      }
      // ... individual segments for all 14 anatomical regions
    }
  },
  "gradcam": {
    "activation_zones": {
      "Atelectasis": {
        "max_activation": 0.9997416734695435,
        "mean_activation": 0.21723315119743347,
        "activation_area": 0.1731109619140625,
        "confidence": 0.6237590909004211
      },
      "Cardiomegaly": {
        "max_activation": 0.9991096258163452,
        "mean_activation": 0.12766727805137634,
        "activation_area": 0.0667266845703125,
        "confidence": 0.6477869153022766
      }
      // ... activation zones for all 18 pathologies
    },
    "pathologies_analyzed": 18,
    "overlays": {
      "Atelectasis": "/tmp/cxr-ai-outputs/patients/PAT_96B81382/studies/STU_E544CA44/full/gradcam_Atelectasis_013b97.png",
      "Cardiomegaly": "/tmp/cxr-ai-outputs/patients/PAT_96B81382/studies/STU_E544CA44/full/gradcam_Cardiomegaly_a74f8c.png"
      // ... overlays for all 18 pathologies
    },
    "overlay_uploads": {
      "Atelectasis": {
        "uploaded": true,
        "filename": "gradcam_Atelectasis_013b97.png",
        "size_bytes": 693391,
        "url": "https://prodelo.s3.amazonaws.com/full-analysis/STU_E544CA44/gradcam/71ff1c01-c5ac-4c2a-b1b4-cb3269de29a0.png",
        "key": "full-analysis/STU_E544CA44/gradcam/71ff1c01-c5ac-4c2a-b1b4-cb3269de29a0.png"
      }
      // ... cloud uploads for all 18 pathology overlays
    },
    "processing_time": 12.623507022857666
  },
  "report": {
    "clinical_impression": "AI analysis indicates multiple potential abnormalities including Cardiomegaly, Fibrosis, Infiltration. Comprehensive clinical evaluation recommended to determine primary pathology and appropriate management.",
    "detailed_findings": [
      {
        "pathology": "Inter-Pathology Clinical Correlations",
        "probability": 0.65,
        "location": "Multiple anatomical regions",
        "severity": "11 clinically significant correlation(s)",
        "confidence": "moderate",
        "description": "URGENT: 5 high-priority pathology correlation(s) identified requiring immediate clinical attention...",
        "clinical_patterns": [
          {
            "pattern_type": "Cardiac decompensation pattern",
            "description": "Multiple findings consistent with heart failure or cardiac dysfunction",
            "clinical_implication": "Comprehensive cardiac evaluation and heart failure management indicated",
            "evidence_level": "Strong"
          }
          // ... additional clinical patterns
        ],
        "urgency_level": "moderate-high"
      },
      {
        "pathology": "Cardiomegaly",
        "probability": 0.6477869153022766,
        "location": "enlarged cardiac silhouette and mediastinum",
        "severity": "Moderate to high probability with notable activation",
        "confidence": "moderate",
        "description": "AI multi-modal analysis detected cardiomegaly with 64.8% classification confidence...",
        "anatomical_details": {
          "Heart": 2.6,
          "Mediastinum": 1.3,
          "Aorta": 0.3
          // ... coverage percentages for relevant anatomical regions
        },
        "gradcam_metrics": {
          "max_activation": 0.9991096258163452,
          "mean_activation": 0.12766727805137634,
          "activation_coverage": 0.0667266845703125,
          "intensity_level": "Very High",
          "focal_points": "Multiple distributed foci",
          "activation_quality": "Strong"
        },
        "spatial_distribution": {
          "primary_quadrant": "Central",
          "pattern": "Focal",
          "secondary_areas": "None",
          "activation_intensity": "High"
        },
        "differential": "Probable cardiomegaly vs pericardial effusion vs prominent cardiac silhouette due to technique...",
        "follow_up": "Echocardiography within 1-2 weeks. Cardiology evaluation recommended...",
        "anatomical_correlation": {
          "Heart": {
            "coverage": 2.6,
            "relevance": "high",
            "anatomical_significance": "Primary pathology site",
            "coverage_quality": "adequate"
          }
          // ... detailed anatomical correlations
        },
        "inter_pathology_correlations": {
          "has_correlations": true,
          "correlation_count": 3,
          "correlation_details": [
            {
              "combined_confidence": 0.6400009095668793
            }
            // ... correlation details
          ]
        }
      }
      // ... detailed findings for all significant pathologies
    ],
    "recommendations": [
      "Clinical correlation strongly recommended for AI-detected abnormalities",
      "Multidisciplinary approach recommended given multiple potential abnormalities",
      "Follow-up imaging to assess progression or response to treatment"
    ],
    "image_quality_assessment": "Limited image quality for comprehensive AI analysis...",
    "ai_analysis_integration": {
      "classification_validation": "AI detected 18 potential pathologies with average confidence 59.3%",
      "segmentation_validation": "Anatomical segmentation identified 14 distinct regions with 1.9% average coverage",
      "gradcam_validation": "GradCAM activation mapping provided for 18 pathologies with 18 high-intensity activation zones",
      "inter_pathology_validation": "Inter-pathology analysis identified 11 clinically significant correlation(s)",
      "multimodal_agreement_score": 0.4374285714285715,
      "ai_human_agreement": 0.9374857142857143,
      "interpretation_certainty": "moderate - satisfactory AI analysis quality with correlation insights",
      "analysis_quality_metrics": {
        "classification_quality": "good",
        "segmentation_quality": "adequate",
        "gradcam_quality": "excellent",
        "correlation_quality": "good"
      },
      "technical_assessment": {
        "total_ai_modalities": 4,
        "successful_analyses": 4,
        "analysis_completeness": "100%"
      }
    },
    "confidence_score": 0.7,
    "raw_vlm_response": "AI-Generated Comprehensive Medical Report..."
  },
  "processing_summary": {
    "total_processing_time": 22.65151309967041,
    "vlm_processing_time": 0.004415988922119141,
    "ai_pipeline_time": 13.958770036697388,
    "timestamp": 1757587822.880437
  }
}
```

**Response Details**:

- **Success & Metadata**:
  - **success**: Boolean indicating analysis completion
  - **establishment_id**: Unique medical establishment identifier
  - **patient_id**: Anonymized patient identifier
  - **study_id**: Unique study session identifier
  - **image_dimensions**: Original image dimensions
  - **original_image**: AWS S3 cloud storage details with signed URLs

- **Classification Results**:
  - **probabilities**: Raw classification probabilities for all 18 pathologies
  - **significant_pathologies**: List of all pathologies detected above threshold
  - **processing_time**: Classification inference time in seconds

- **Segmentation Results**:
  - **coverage_percent**: Percentage coverage for each of 14 anatomical regions
  - **mask_shape**: Segmentation mask dimensions [512, 512]
  - **anatomical_classes**: Complete list of 14 anatomical structures
  - **overlay**: Combined segmentation overlay file path
  - **overlay_upload**: AWS S3 cloud storage for combined overlay
  - **individual_segment_uploads**: Individual AWS S3 uploads for each anatomical region

- **GradCAM Analysis**:
  - **activation_zones**: Detailed activation metrics for each pathology
    - **max_activation**: Peak activation intensity (0.0-1.0)
    - **mean_activation**: Average activation across region
    - **activation_area**: Percentage of area with activation
    - **confidence**: Classification confidence for this pathology
  - **pathologies_analyzed**: Total number of pathologies (18)
  - **overlays**: Local file paths for GradCAM visualizations
  - **overlay_uploads**: AWS S3 cloud storage for all GradCAM overlays
  - **processing_time**: GradCAM generation time in seconds

- **Comprehensive Medical Report**:
  - **clinical_impression**: Overall AI assessment summary
  - **detailed_findings**: Comprehensive analysis for each significant pathology
    - **Inter-pathology correlations**: Clinical pattern analysis
    - **Individual pathology analysis**: Detailed findings with:
      - **Anatomical details**: Region-specific coverage percentages
      - **GradCAM metrics**: Activation analysis with quality scores
      - **Spatial distribution**: Anatomical localization information
      - **Differential diagnosis**: Clinical considerations
      - **Follow-up recommendations**: Evidence-based next steps
      - **Anatomical correlation**: Clinical significance scoring
      - **Inter-pathology correlations**: Related findings analysis
  - **recommendations**: Clinical action items
  - **image_quality_assessment**: Technical quality evaluation
  - **ai_analysis_integration**: Multi-modal AI validation metrics
  - **confidence_score**: Overall report confidence (0.0-1.0)
  - **raw_vlm_response**: Complete AI-generated medical report text

- **Processing Summary**:
  - **total_processing_time**: Complete analysis duration
  - **vlm_processing_time**: Medical report generation time
  - **ai_pipeline_time**: Combined AI model inference time
  - **timestamp**: Unix timestamp of analysis completion

**Advanced Features**:
- **Cloud Storage Integration**: AWS S3 with signed URLs for all visualizations
- **Multi-Modal AI Analysis**: Classification + Segmentation + GradCAM + Report Generation
- **Clinical Pattern Recognition**: Inter-pathology correlation analysis
- **Evidence-Based Recommendations**: Medical guideline-based follow-up suggestions
- **Comprehensive Quality Metrics**: Technical and clinical quality assessment
- **Anatomical Localization**: Precise region-specific analysis for each finding

**File Management**:
- **Structured Cloud Storage**: Organized by study/analysis type hierarchy
- **Signed URLs**: Time-limited secure access to visualizations
- **Individual Region Exports**: Separate files for each anatomical segment
- **Complete Visualization Suite**: Original, overlays, masks, and GradCAM outputs

**Clinical Integration**:
- **Evidence-Based Analysis**: References to medical guidelines and literature
- **Urgency Classification**: Prioritized clinical patterns and recommendations
- **Multi-Modal Validation**: Cross-validation between AI analysis methods
- **Quality Assurance**: Automated technical and clinical quality assessment

### File Upload Endpoints

#### `POST /upload`
**Description**: Upload and validate medical images

**Module**: `routes/upload.py`

**Request**:
- **Content-Type**: `multipart/form-data`
- **Body**: 
  - `file`: Image file (JPEG, PNG, DICOM)

**Response**:
```json
{
  "upload_id": "upload_20250911_143022",
  "filename": "chest_xray.jpg",
  "file_size": 2048576,
  "file_type": "image/jpeg",
  "validation": {
    "is_valid": true,
    "image_dimensions": [2048, 2048],
    "color_channels": 1,
    "file_format": "JPEG"
  },
  "preprocessing_ready": true,
  "storage_location": "temp/upload_20250911_143022.jpg"
}
```

## 🔧 Request/Response Details

### Supported File Formats

| Format | Extension | MIME Type | Notes |
|--------|-----------|-----------|--------|
| JPEG | `.jpg`, `.jpeg` | `image/jpeg` | Most common format |
| PNG | `.png` | `image/png` | Lossless compression |
| DICOM | `.dcm` | `application/dicom` | Medical imaging standard |

### Error Responses

#### `400 Bad Request`
```json
{
  "detail": "Invalid file format. Supported formats: JPEG, PNG, DICOM"
}
```

#### `413 Payload Too Large`
```json
{
  "detail": "File size exceeds maximum limit of 50MB"
}
```

#### `422 Unprocessable Entity`
```json
{
  "detail": [
    {
      "loc": ["body", "file"],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

#### `500 Internal Server Error`
```json
{
  "detail": "Model inference failed. Please try again or contact support."
}
```


## 📚 Interactive Documentation

### Swagger UI
- **URL**: `http://localhost:8000/docs`
- **Features**: Interactive API testing, request/response examples
- **Authentication**: None required (development)

### ReDoc
- **URL**: `http://localhost:8000/redoc`
- **Features**: Clean documentation layout, code examples
- **Export**: OpenAPI 3.0 specification
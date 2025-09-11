# Chest X-Ray AI Analysis API

A comprehensive medical AI API for chest X-ray analysis, providing multi-label pathology classification, anatomical segmentation, GradCAM explanations, and automated medical report generation.

## 🩺 Overview

This API combines state-of-the-art deep learning models to provide comprehensive chest X-ray analysis:

- **Multi-label Classification**: 18 pathology detection using TorchXRayVision DenseNet-121
- **Anatomical Segmentation**: Lung and cardiac region segmentation with PSPNet
- **GradCAM Visualization**: Pathology activation heatmaps for explainable AI
- **Automated Reporting**: AI-generated medical reports with clinical integration
- **Streamlit UI**: Interactive web interface for medical professionals

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Streamlit UI   │ ──▶│   FastAPI API    │ ──▶│  AI Models      │
│   (Port 8501)   │    │   (Port 8000)    │    │  TorchXRayVision│
└─────────────────┘    └──────────────────┘    └─────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  MinIO Storage   │
                    │  (File uploads)  │
                    └──────────────────┘
```

## 🔧 Resources

### Core Dependencies
- **[TorchXRayVision](https://github.com/mlmed/torchxrayvision)**: Pre-trained chest X-ray models and preprocessing
- **PyTorch**: Deep learning framework with CUDA/MPS support
- **FastAPI**: High-performance API framework
- **Streamlit**: Interactive web interface
- **OpenCV**: Image processing and visualization
- **PIL/Pillow**: Image manipulation and format support

### AI Models
- **Classification**: DenseNet-121 (`densenet121-res224-all`) - 18 pathology detection
- **Segmentation**: PSPNet with enhanced anatomical region detection
- **GradCAM**: Layer-wise activation visualization for explainable AI

## 🐳 Docker Deployment

### Quick Start
```bash
# Build the Docker image
docker build -t cxr-ai-api .

# Run the container with both API and UI
docker run -p 8000:8000 -p 8501:8501 cxr-ai-api
```

### Environment Variables
```bash
# Storage Configuration
STORAGE_PROVIDER=minio           # or 's3'
STORAGE_BUCKET=cxr-analysis
MINIO_ENDPOINT=http://localhost:9000
MINIO_ACCESS_KEY=your_access_key
MINIO_SECRET_KEY=your_secret_key

# AI Models Configuration
GEMINI_API_KEY=your_gemini_key   # For advanced report generation
```

### Production Deployment
```bash
# With environment file
docker run -p 8000:8000 -p 8501:8501 \
  --env-file .env \
  -v /path/to/storage:/app/data \
  cxr-ai-api
```

## 🚀 Local Setup

### Prerequisites
- Python 3.11+
- Conda or Miniconda
- CUDA-compatible GPU (optional, for faster inference)

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd cxr-ai-api

# Create conda environment
conda env create -f environment.yml
conda activate cxr-ai

# Install additional dependencies
pip install -r pip_requirements.txt

# Start the application
./start.sh
```

The start script will:
1. Pre-download all AI models (first run may take several minutes)
2. Start FastAPI server on port 8000
3. Start Streamlit UI on port 8501
4. Initialize all required services

### Development Setup
```bash
# Start only the API server
conda run -n cxr-ai uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# Start only the Streamlit UI
conda run -n cxr-ai streamlit run app.py --server.port 8501

# Run tests
conda run -n cxr-ai python test_classification.py
conda run -n cxr-ai python test_segmentation.py
```

## 📡 API Documentation

### Base URL
- **Development**: `http://localhost:8000`
- **Production**: `https://your-domain.com`

### Authentication
Currently no authentication required. Add API keys or OAuth for production use.

### Content Types
- **Input**: `multipart/form-data` (file uploads)
- **Output**: `application/json`

## 🔍 API Endpoints

### 1. Full Analysis Pipeline
**`POST /predict/full-analysis`**

Complete chest X-ray analysis including classification, segmentation, GradCAM, and report generation.

**Parameters:**
- `file` (UploadFile): JPEG/PNG/DICOM chest X-ray image
- `establishment_id` (str, optional): Medical facility identifier
- `patient_id` (str, optional): Patient identifier  
- `study_id` (str, optional): Study identifier

**Response:**
```json
{
  "success": true,
  "metadata": {
    "establishment_id": "EST_A1B2C3D4",
    "patient_id": "PAT_E5F6G7H8",
    "study_id": "STU_I9J0K1L2",
    "image_dimensions": [512, 512],
    "original_image": {
      "uploaded": true,
      "url": "https://storage.example.com/path/to/image.jpg"
    }
  },
  "classification": {
    "probabilities": {
      "Atelectasis": 0.12,
      "Cardiomegaly": 0.89,
      "Consolidation": 0.05,
      "Edema": 0.15,
      "Effusion": 0.08,
      "Emphysema": 0.02,
      "Fibrosis": 0.03,
      "Hernia": 0.01,
      "Infiltration": 0.18,
      "Mass": 0.04,
      "Nodule": 0.06,
      "Pleural_Thickening": 0.09,
      "Pneumonia": 0.22,
      "Pneumothorax": 0.03
    },
    "significant_pathologies": ["Cardiomegaly", "Pneumonia"],
    "processing_time": 0.45
  },
  "segmentation": {
    "anatomical_classes": ["Left Lung", "Right Lung", "Heart"],
    "overlay": "/tmp/segmentation_overlay.png",
    "coverage_percent": {
      "Left Lung": 45.2,
      "Right Lung": 43.8,
      "Heart": 8.9
    },
    "processing_time": 1.23
  },
  "gradcam": {
    "activation_zones": {
      "Cardiomegaly": {
        "probability": 0.89,
        "activation_strength": 0.76,
        "primary_region": "cardiac_silhouette",
        "overlay_path": "/tmp/gradcam_cardiomegaly.png"
      }
    },
    "pathologies_analyzed": 14,
    "processing_time": 2.1
  },
  "report": {
    "clinical_impression": "Moderate cardiomegaly with possible early pneumonic changes in the right lower lobe.",
    "detailed_findings": [
      {
        "finding": "Cardiomegaly",
        "severity": "moderate",
        "location": "cardiac silhouette",
        "confidence": 0.89
      }
    ],
    "recommendations": [
      "Echocardiography recommended for cardiac assessment",
      "Follow-up chest X-ray in 2-4 weeks"
    ],
    "image_quality_assessment": "Good quality PA chest radiograph with adequate inspiration",
    "confidence_score": 0.87
  },
  "processing_summary": {
    "total_processing_time": 4.15,
    "ai_pipeline_time": 3.78,
    "vlm_processing_time": 0.37,
    "timestamp": 1625097600
  }
}
```

### 2. Classification Only
**`POST /predict/classification`**

Multi-label pathology classification with calibrated probabilities.

**Parameters:**
- `files` (List[UploadFile]): One or more chest X-ray images
- `establishment_id` (str, optional)
- `patient_id` (str, optional)

**Response:**
```json
{
  "success": true,
  "results": [
    {
      "filename": "chest_xray_001.jpg",
      "probabilities": {
        "Atelectasis": 0.12,
        "Cardiomegaly": 0.89,
        "Consolidation": 0.05
      },
      "calibrated_probabilities": {
        "Atelectasis": 0.08,
        "Cardiomegaly": 0.92,
        "Consolidation": 0.03
      },
      "significant_findings": ["Cardiomegaly"],
      "processing_time": 0.45
    }
  ]
}
```

### 3. Segmentation Only
**`POST /predict/segmentation`**

Anatomical region segmentation with coverage analysis.

**Parameters:**
- `file` (UploadFile): Chest X-ray image
- `establishment_id` (str, optional)
- `patient_id` (str, optional)
- `study_id` (str, optional)

**Response:**
```json
{
  "success": true,
  "establishment_id": "EST_A1B2C3D4",
  "patient_id": "PAT_E5F6G7H8", 
  "study_id": "STU_I9J0K1L2",
  "original_image": "/downloads/original_image.png",
  "masks": {
    "Left Lung": "/downloads/mask_left_lung.png",
    "Right Lung": "/downloads/mask_right_lung.png",
    "Heart": "/downloads/mask_heart.png"
  },
  "overlay": "/downloads/segmentation_overlay.png",
  "coverage_percent": {
    "Left Lung": 45.2,
    "Right Lung": 43.8,
    "Heart": 8.9
  },
  "quality_metrics": {
    "lung_expansion": 0.89,
    "cardiac_ratio": 0.52,
    "symmetry_score": 0.94
  },
  "total_anatomical_regions": 3,
  "processing_time": 1.23
}
```

### 4. GradCAM Visualization
**`POST /predict/gradcam`**

Generate activation heatmaps for pathology localization.

**Parameters:**
- `file` (UploadFile): Chest X-ray image
- `pathology` (str, optional): Specific pathology to analyze
- `include_overlay` (bool): Include overlay visualization

**Response:**
```json
{
  "success": true,
  "pathology_activations": {
    "Cardiomegaly": {
      "probability": 0.89,
      "activation_strength": 0.76,
      "center_of_mass": [256, 180],
      "activation_area": 0.23,
      "heatmap_url": "/downloads/gradcam_cardiomegaly.png"
    }
  },
  "overlay_image": "/downloads/gradcam_overlay.png",
  "processing_time": 1.8
}
```

### Error Responses
```json
{
  "detail": "Invalid file format. Supported: JPEG, PNG, DICOM",
  "error_code": "INVALID_FORMAT",
  "timestamp": 1625097600
}
```

**Common Error Codes:**
- `INVALID_FORMAT`: Unsupported file format
- `FILE_TOO_LARGE`: File exceeds size limit (25MB)
- `PROCESSING_FAILED`: AI model processing error
- `STORAGE_ERROR`: File upload/storage failure

## 🧠 Model Architecture Details

### Classification Model
- **Architecture**: DenseNet-121 with TorchXRayVision weights
- **Input**: 224×224 grayscale, normalized to [-1024, +1024] HU range
- **Output**: 18 pathology probabilities with calibration
- **Calibration**: Official TorchXRayVision PPV80 thresholds

**Supported Pathologies:**
1. Atelectasis
2. Cardiomegaly  
3. Consolidation
4. Edema
5. Effusion
6. Emphysema
7. Fibrosis
8. Hernia
9. Infiltration
10. Mass
11. Nodule
12. Pleural Thickening
13. Pneumonia
14. Pneumothorax
15. (Additional pathologies as per TorchXRayVision)

### Segmentation Model
- **Architecture**: PSPNet (Pyramid Scene Parsing Network)
- **Backbone**: Enhanced feature extraction with TorchXRayVision integration
- **Output**: Multi-class anatomical segmentation masks
- **Post-processing**: Probability maps with contour detection

**Anatomical Regions:**
- Left Lung
- Right Lung
- Heart/Cardiac Silhouette
- Mediastinum (when detected)
- Diaphragm (when detected)

### GradCAM Implementation
- **Layers**: DenseBlock4, Transition3, DenseBlock3
- **Method**: Guided backpropagation with class activation mapping
- **Visualization**: Heatmap overlay with anatomical contours
- **Configuration**: Pathology-specific optimization parameters

## 📁 File Structure

```
cxr-ai-api/
├── 📄 main.py                 # FastAPI application entry point
├── 📄 app.py                  # Streamlit UI application
├── 📄 start.sh                # Docker startup script
├── 📄 Dockerfile              # Container configuration
├── 📄 environment.yml         # Conda environment
├── 📄 pip_requirements.txt    # Python dependencies
├── 📄 README.md               # This documentation
├── 📄 BENCHMARKS.md           # Model performance metrics
│
├── 📂 models/                 # AI model implementations
│   ├── 📄 classification.py   # DenseNet-121 wrapper
│   ├── 📄 segmentation.py     # PSPNet implementation  
│   ├── 📄 gradcam.py          # GradCAM visualization
│   ├── 📄 preprocessing.py    # Image preprocessing pipeline
│   ├── 📄 calibration.py      # Model calibration utilities
│   └── 📄 report_generation.py # AI report generation
│
├── 📂 routes/                 # FastAPI route handlers
│   ├── 📄 classify.py         # Classification endpoints
│   ├── 📄 segment.py          # Segmentation endpoints
│   ├── 📄 gradcam.py          # GradCAM endpoints
│   ├── 📄 full.py             # Full analysis pipeline
│   ├── 📄 upload.py           # File upload utilities
│   └── 📄 report.py           # Report generation endpoints
│
├── 📂 tests/                  # Test scripts
│   ├── 📄 test_classification.py # Classification testing
│   └── 📄 test_segmentation.py  # Segmentation testing
│
└── 📂 docs/                   # Additional documentation
    ├── 📄 API_REFERENCE.md    # Detailed API reference
    ├── 📄 DEPLOYMENT.md       # Production deployment guide
    └── 📄 CONTRIBUTING.md     # Development guidelines
```

## 🧪 Testing

### Unit Tests
```bash
# Test classification pipeline
python test_classification.py

# Test segmentation pipeline  
python test_segmentation.py

# Run specific test with image
python test_classification.py --image path/to/chest_xray.jpg
```

### Performance Benchmarks
See `BENCHMARKS.md` for detailed model performance metrics across different datasets:
- NIH ChestX-ray14
- Google 
- RSNA
- SIIM
- PadChest
- VinBrain

### Load Testing
```bash
# Install testing tools
pip install locust requests

# Run load tests
locust -f tests/load_test.py --host=http://localhost:8000
```

## 🔐 Security Considerations

### Production Deployment
1. **Authentication**: Implement JWT or OAuth2 for API access
2. **Rate Limiting**: Configure request throttling
3. **Input Validation**: Strict file type and size validation
4. **HTTPS**: Enable SSL/TLS encryption
5. **CORS**: Configure appropriate origins for web access

### Data Privacy
- **HIPAA Compliance**: Ensure proper handling of medical data
- **Data Retention**: Configure automatic cleanup of processed files
- **Audit Logging**: Log all API access and processing activities
- **Encryption**: Encrypt files at rest and in transit

## 🚀 Performance Optimization

### Hardware Requirements
- **Minimum**: 8GB RAM, 4 CPU cores
- **Recommended**: 16GB RAM, 8 CPU cores, NVIDIA GPU (4GB+ VRAM)
- **Storage**: 10GB for models and temporary files

### Optimization Tips
1. **GPU Acceleration**: Use CUDA or MPS for faster inference
2. **Model Quantization**: Consider INT8 quantization for production
3. **Batch Processing**: Process multiple images in batches
4. **Caching**: Implement Redis for frequent model predictions
5. **CDN**: Use CloudFront or similar for static file delivery

### Scaling Options
- **Horizontal**: Deploy multiple API instances with load balancer
- **Vertical**: Increase instance size for higher throughput
- **GPU Clustering**: Use multiple GPUs for parallel processing
- **Kubernetes**: Container orchestration for auto-scaling

## 🔧 Configuration

### Environment Variables
```bash
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false

# Model Configuration
MODEL_DEVICE=cuda              # cuda, mps, cpu
BATCH_SIZE=4
MODEL_CACHE_DIR=/app/models

# Storage Configuration
STORAGE_PROVIDER=minio         # minio, s3, local
STORAGE_BUCKET=cxr-analysis
MINIO_ENDPOINT=http://localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin

# Report Generation
GEMINI_API_KEY=your_key_here
REPORT_PROVIDER=ai_only        # ai_only, gemini, claude

# Logging
LOG_LEVEL=INFO
LOG_FORMAT=json
```

### Model Configuration
```python
# models/config.py
CLASSIFICATION_CONFIG = {
    "model_name": "densenet121-res224-all",
    "input_size": 224,
    "device": "cuda",
    "calibration": True
}

SEGMENTATION_CONFIG = {
    "model_name": "PSPNet_Enhanced", 
    "threshold": 0.5,
    "post_process": True
}

GRADCAM_CONFIG = {
    "target_layers": ["denseblock4", "transition3"],
    "guided_backprop": True,
    "overlay_alpha": 0.6
}
```

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create a feature branch
3. Install development dependencies
4. Run tests before committing
5. Submit pull request with detailed description

### Code Style
- **Python**: Follow PEP 8 with Black formatting
- **Documentation**: Use Google-style docstrings
- **Testing**: Maintain >80% code coverage
- **Commits**: Use conventional commit messages

### Issue Reporting
Please use GitHub issues for:
- Bug reports with reproducible examples
- Feature requests with detailed specifications
- Performance issues with profiling data
- Documentation improvements

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **TorchXRayVision**: Medical imaging models and datasets
- **PyTorch**: Deep learning framework
- **FastAPI**: Modern API framework
- **Streamlit**: Interactive web applications
- **Medical AI Community**: Open-source medical imaging tools

## 📞 Support

### Documentation
- **API Reference**: [/docs](http://localhost:8000/docs) (when running)
- **Interactive API**: [/redoc](http://localhost:8000/redoc)
- **GitHub Wiki**: Additional tutorials and examples

### Community
- **GitHub Issues**: Bug reports and feature requests
- **Discussions**: Q&A and general discussion
- **Discord**: Real-time community chat (link TBD)

### Professional Support
For commercial deployments and professional support:
- Email: support@example.com
- Website: https://example.com
- Phone: +1-555-123-4567

---

**⚠️ Medical Disclaimer**: This software is for research and educational purposes only. Not intended for clinical diagnosis or treatment decisions. Always consult qualified medical professionals for patient care.

**🔒 HIPAA Notice**: Ensure compliance with healthcare data protection regulations when deploying in production environments.

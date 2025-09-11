# Chest X-Ray AI Analysis API

A comprehensive medical imaging analysis API that combines pretrained deep learning models to provide automated chest X-ray analysis with classification, segmentation, and explainable AI capabilities.

## 📚 Documentation

- [📖 **README**](README.md) - Project overview and quick start
- [🚀 **API Reference**](API_REFERENCE.md) - Complete API endpoint documentation
- [🧠 **Model Documentation**](MODEL_DOCUMENTATION.md) - AI models and implementations
- [📊 **Benchmarks**](BENCHMARKS.md) - Performance metrics and validation results

## 🚀 Features

### AI Models
- **Multi-label Classification**: 18 pathology detection using TorchXRayVision DenseNet-121
- **Anatomical Segmentation**: 14 anatomical targets segmented with PSPNet:
    - Left Clavicle
    - Right Clavicle
    - Left Scapula
    - Right Scapula
    - Left Lung
    - Right Lung
    - Left Hilus Pulmonis
    - Right Hilus Pulmonis
    - Heart
    - Aorta
    - Facies Diaphragmatica
    - Mediastinum
    - Weasand
    - Spine
- **GradCAM Visualization**: Pathology activation heatmaps for explainable AI
- **Automated Reporting**: AI-generated medical reports with clinical integration

### User Interface
- **FastAPI Backend**: RESTful API with automatic OpenAPI documentation
- **Streamlit Frontend**: Interactive web interface for medical professionals
- **File Upload Support**: Secure image upload and processing pipeline

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Streamlit UI  │ ──▶│   FastAPI API    │ ──▶│  AI Models      │
│   (Port 8501)   │    │   (Port 8000)    │    │  TorchXRayVision│
└─────────────────┘    └──────────────────┘    └─────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │ MinIO/S3 Storage │
                    │  (File uploads)  │
                    └──────────────────┘
```

## 🔬 Supported Pathologies

The system can detect 18 different chest pathologies:
- Atelectasis
- Cardiomegaly  
- Consolidation
- Edema
- Effusion
- Emphysema
- Fibrosis
- Hernia
- Infiltration
- Mass
- Nodule
- Pleural Thickening
- Pneumonia
- Pneumothorax
- Fracture
- Lung Lesion
- Lung Opacity
- No Finding

## 📋 API Endpoints

### Core Analysis Endpoints
- `POST /predict/full-analysis` - Complete chest X-ray analysis pipeline
- `POST /predict/classification` - Multi-label pathology classification only
- `POST /predict/segmentation` - Anatomical region segmentation only
- `POST /predict/gradcam` - GradCAM visualization generation

### Utility Endpoints
- `GET /docs` - Interactive API documentation
- `GET /openapi.json` - OpenAPI specification

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Conda package manager
- CUDA-compatible GPU (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/kaltisami/cxr-ai-api.git
   cd cxr-ai-api
   ```

2. **Setup Conda environment**
   ```bash
   conda env create -f environment.yml
   conda activate cxr-ai
   ```

3. **Install additional dependencies**
   ```bash
   pip install -r pip_requirements.txt
   ```

4. **Start the application**
   ```bash
   ./start.sh
   ```

This will start both:
- FastAPI server on `http://localhost:8000`
- Streamlit UI on `http://localhost:8501`

### Alternative Manual Start

Start services individually:

```bash
# Activate environment
conda activate cxr-ai

# Start FastAPI server
uvicorn main:app --host 0.0.0.0 --port 8000

# Start Streamlit UI (in another terminal)
streamlit run app.py --server.port 8501
```

## 🔧 Configuration

### Environment Variables

- `MODEL_CACHE_DIR`: Directory for model caching (default: `./models/cache`)
- `UPLOAD_DIR`: Directory for uploaded files (default: `./uploads`)
- `MAX_FILE_SIZE`: Maximum upload file size in MB (default: 50)

#### Cloud Storage Configuration

For AWS S3:
```env
STORAGE_PROVIDER=s3
STORAGE_BUCKET=<your-bucket-name>
AWS_REGION=eu-west-3
AWS_ACCESS_KEY_ID="<your-access-key-id>"
AWS_SECRET_ACCESS_KEY="<your-secret-access-key>"
```

For local MinIO:
```env
STORAGE_PROVIDER=minio
STORAGE_BUCKET=test-bucket
MINIO_ENDPOINT=http://127.0.0.1:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
```

### Model Configuration
The application automatically downloads and caches required models on first run:
- TorchXRayVision DenseNet-121 for classification
- PSPNet for segmentation

## 📊 Usage Examples

### Using the API

```python
import requests
import json

# Upload and analyze chest X-ray
with open('chest_xray.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/predict/full-analysis', files=files)
    
results = response.json()
print(json.dumps(results, indent=2))
```

### Using the Web Interface

1. Navigate to `http://localhost:8501`
2. Upload a chest X-ray image (JPEG, PNG, DICOM)
3. Select analysis type (Classification, Segmentation, or Full Analysis)
4. View results with visualizations and confidence scores

## 🧪 Testing

Run the test suite to verify installation:

```bash
# Test classification model
python test_classification.py

# Test segmentation model  
python test_segmentation.py
```

Or use the configured tasks:
```bash
# Run classification tests
conda run -n cxr-ai python test_classification.py

# Run segmentation tests
conda run -n cxr-ai python test_segmentation.py
```

## 📁 Project Structure

```
cxr-ai-api/
├── app.py                 # Streamlit web interface
├── main.py               # FastAPI application entry point
├── start.sh              # Application startup script
├── environment.yml       # Conda environment specification
├── pip_requirements.txt  # Additional Python dependencies
├── openapi.json         # API specification
├── models/              # AI model implementations
│   ├── classification.py
│   ├── segmentation.py
│   ├── gradcam.py
│   ├── preprocessing.py
│   └── report_generation.py
├── routes/              # FastAPI route handlers
│   ├── classify.py
│   ├── segment.py
│   ├── gradcam.py
│   ├── full.py
│   ├── report.py
│   └── upload.py
├── test_classification.py
└── test_segmentation.py
```

## 🐳 Docker Deployment

Build and run with Docker:

```bash
# Build image
docker build -t cxr-ai-api .

# Run container
docker run -p 8000:8000 -p 8501:8501 cxr-ai-api
```

## 📈 Performance Benchmarks

See [BENCHMARKS.md](BENCHMARKS.md) for detailed performance metrics and validation results.

## 🔒 Security Considerations

- Input validation for uploaded files
- File type and size restrictions
- Secure temporary file handling
- Rate limiting for API endpoints
- CORS configuration for production

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request


## 🙏 Acknowledgments

- [TorchXRayVision](https://github.com/mlmed/torchxrayvision) for pre-trained models
- [FastAPI](https://fastapi.tiangolo.com/) for the web framework
- [Streamlit](https://streamlit.io/) for the user interface
- [PyTorch](https://pytorch.org/) for deep learning capabilities


---

**Note**: This software is intended for research and educational purposes. It should not be used for clinical decision-making without proper validation and regulatory approval.

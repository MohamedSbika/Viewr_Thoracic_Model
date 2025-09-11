#!/bin/bash

# Docker startup script for CXR AI Analysis System
# Thisecho ""
echo "🚀 Starting API server on 0.0.0.0:8000..."
conda run -n cxr-ai uvicorn main:app --host 0.0.0.0 --port 8000 &
API_PID=$!ipt starts both the FastAPI backend and Streamlit frontend

echo "🫁 Starting CXR AI Analysis System in Docker..."
echo "=============================================="

# Function to cleanup background processes
cleanup() {
    echo "🛑 Shutting down services..."
    if [ ! -z "$API_PID" ]; then
        kill $API_PID 2>/dev/null
        echo "   API server stopped"
    fi
    if [ ! -z "$STREAMLIT_PID" ]; then
        kill $STREAMLIT_PID 2>/dev/null
        echo "   Streamlit app stopped"
    fi
    exit 0
}

# Set trap to cleanup on script exit
trap cleanup SIGINT SIGTERM

# Pre-download and initialize all models
echo "📥 Pre-downloading and initializing all AI models..."
echo "⏳ This may take a few minutes on first run..."

# Run a Python script to load all models and exit
conda run -n cxr-ai python << 'EOF'
import sys
import os
sys.path.append('/app/cxr-ai')

print("🧠 Loading classification model...")
try:
    from models.classification import _load_model
    model = _load_model()
    print("✅ Classification model loaded and cached successfully!")
except Exception as e:
    print(f"❌ Error loading classification model: {e}")
    sys.exit(1)

print("🎯 Loading segmentation model...")
try:
    from models.segmentation import get_model
    seg_model = get_model()
    print("✅ Segmentation model loaded and cached successfully!")
except Exception as e:
    print(f"❌ Error loading segmentation model: {e}")
    sys.exit(1)

print("� Initializing other components...")
try:
    # Import other components to ensure they work
    from models.gradcam import setup_gradcam_hooks
    from models.report_generation import generate_report
    print("✅ All components initialized successfully!")
except Exception as e:
    print(f"⚠️  Warning: Some components may not be fully available: {e}")

print("✅ All models pre-loaded and cached!")
EOF

if [ $? -ne 0 ]; then
    echo "❌ Model pre-loading failed"
    exit 1
fi

echo ""
echo "� Starting API server on 0.0.0.0:8000..."
uvicorn main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

# Give the API a moment to start
sleep 5

# Verify API is responsive
echo "🔍 Verifying API is ready..."
for i in {1..10}; do
    if curl -s -f http://localhost:8000/ping > /dev/null; then
        echo "✅ API server is running on http://0.0.0.0:8000"
        echo "   API Documentation: http://localhost:8000/docs"
        break
    else
        echo "   Attempt $i/10: API starting up..."
        sleep 2
    fi
    
    if [ $i -eq 10 ]; then
        echo "❌ API server failed to start"
        echo "📋 Checking API process..."
        if kill -0 $API_PID 2>/dev/null; then
            echo "   API process is running (PID: $API_PID)"
        else
            echo "   API process has died"
        fi
        cleanup
    fi
done

# Start the Streamlit app
echo "🎨 Starting Streamlit interface on 0.0.0.0:8501..."
conda run -n cxr-ai streamlit run app.py --server.port 8501 --server.address 0.0.0.0 &
STREAMLIT_PID=$!

# Wait a moment for Streamlit to start
sleep 5

echo "✅ Streamlit app is running on http://0.0.0.0:8501"
echo ""
echo "🎉 System is ready!"
echo "=============================================="
echo "📊 Streamlit UI: http://localhost:8501"
echo "🔧 API Docs:     http://localhost:8000/docs"
echo "🩺 API Health:   http://localhost:8000/ping"
echo ""
echo "Services are running in Docker container..."
echo "Press Ctrl+C to stop all services"

# Keep the script running and wait for either process to exit
wait

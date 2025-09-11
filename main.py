from dotenv import load_dotenv
load_dotenv(".env")          

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routes import upload, classify, segment, gradcam, report, full

app = FastAPI(
    title="Chest X-Ray AI Analysis API",
    description="API for multi-label classification, segmentation, Grad-CAM, and report generation.",
    version="0.1.0"
)

@app.get("/")
async def root():
    return {"message": "Welcome to the Chest X-Ray AI Analysis API"}

# CORS (allow React frontend on localhost:3000 etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/ping")
async def ping():
    """Simple liveness-probe endpoint."""
    return {"msg": "pong"}

# app.include_router(upload.router)
app.include_router(classify.router)
app.include_router(segment.router)
app.include_router(gradcam.router)
app.include_router(full.router)
# app.include_router(report.router)
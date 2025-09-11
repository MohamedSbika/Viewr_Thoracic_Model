FROM continuumio/miniconda3:latest

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libfontconfig1 \
    libxrender1 \
    libgomp1 \
    curl \
    net-tools \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/cxr-ai

# Copy only dependency files first for better caching
COPY environment.yml ./environment.yml
COPY pip_requirements.txt ./pip_requirements.txt

# Create conda environment
RUN conda env create -f environment.yml && conda clean -afy

# Install pip requirements in the created environment
RUN /opt/conda/envs/cxr-ai/bin/pip install --no-cache-dir -r pip_requirements.txt

# Install additional Streamlit dependencies (separate layer for better caching)
RUN /opt/conda/envs/cxr-ai/bin/pip install --no-cache-dir streamlit>=1.45.0 plotly>=5.15.0

# Set PATH to use the created environment
ENV PATH=/opt/conda/envs/cxr-ai/bin:$PATH

# Now copy the rest of the code
COPY . .

# Make start script executable
RUN chmod +x start.sh

EXPOSE 8000 8501

CMD ["./start.sh"]

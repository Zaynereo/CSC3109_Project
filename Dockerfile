# Aerial Scene Recognition - Streamlit inference container
FROM python:3.12-slim

# libgomp1 is required by the PyTorch CPU wheels.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch (much smaller than the CUDA build) + Streamlit UI deps.
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch torchvision \
    streamlit pillow

# Application code, model definitions, and the trained checkpoints.
COPY src/   ./src/
COPY app/   ./app/
COPY model/ ./model/

EXPOSE 8501

CMD ["streamlit", "run", "app/app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]

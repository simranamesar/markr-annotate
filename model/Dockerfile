# Official PyTorch runtime: ships torch + torchvision + CUDA so the same image
# runs on GPU (datalab) and CPU (falls back automatically via MARKR_DEVICE=auto).
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app

# OpenCV headless needs a couple of shared libs even in the -headless build.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Cache downloaded weights on a mounted volume (see docker-compose).
ENV MARKR_WEIGHTS_DIR=/weights HF_HOME=/weights TORCH_HOME=/weights
EXPOSE 9000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9000"]

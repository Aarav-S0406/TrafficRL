FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y gcc && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --progress-bar on -r requirements.txt

COPY . .

EXPOSE 7860

# Default: Gradio demo for HuggingFace Spaces
# Override: docker run ... python train.py
CMD ["python", "app.py"]

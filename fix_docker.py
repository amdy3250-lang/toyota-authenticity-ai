content = """FROM python:3.11-slim

RUN apt-get update && apt-get install -y tesseract-ocr libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

RUN python -c "import torch; print('Torch version:', torch.__version__)"

RUN pip install --no-cache-dir -r requirements.txt

ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

EXPOSE 3000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "3000"]
"""

with open('Dockerfile', 'w', newline='\n', encoding='utf-8') as f:
    f.write(content)

print("Dockerfile fixed successfully!")
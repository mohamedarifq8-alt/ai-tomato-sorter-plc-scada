FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGROVISION_NO_BROWSER=1 \
    PLC_BIND_HOST=0.0.0.0 \
    PLC_HOST=127.0.0.1 \
    PLC_PORT=5020

WORKDIR /app

# Runtime shared libraries required by onnxruntime and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY index.html vision_server.py virtual_plc.py run_system.py evaluate_external.py test_sorting_fix.py classes.json best_tomato_cls_v2.onnx ./
COPY assets ./assets

EXPOSE 8000 5020

CMD ["python", "run_system.py", "--no-browser"]

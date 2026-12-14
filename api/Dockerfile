FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/__init__.py ./src/
COPY config.yaml .
COPY src/api.py src/predict.py ./src/
COPY src/common/ ./src/common/
COPY src/preprocessing/ ./src/preprocessing/

EXPOSE 8000
CMD ["uvicorn","src.api:app","--host","0.0.0.0","--port","8000"]

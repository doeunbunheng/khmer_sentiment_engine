FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY model/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 120 "pip>=25.2" && \
    pip install --timeout 120 --resume-retries 10 -r requirements.txt

COPY src/__init__.py ./src/
COPY config.yaml .
COPY model/server.py ./
COPY src/predict.py ./src/
COPY src/common/config.py ./src/common/
COPY src/models/local_model.py src/models/aspects.py ./src/models/
COPY src/preprocessing/ ./src/preprocessing/

EXPOSE 8001
CMD ["uvicorn","server:app","--host","0.0.0.0","--port","8001"]

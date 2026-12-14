FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY app/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 120 "pip>=25.2" && \
    pip install --timeout 120 --resume-retries 10 -r requirements.txt

COPY src/__init__.py ./src/
COPY app/ ./app/
COPY .streamlit/config.toml ./.streamlit/
COPY src/common/collect.py ./src/common/
COPY src/collectors/ ./src/collectors/
COPY src/preprocessing/ ./src/preprocessing/

EXPOSE 8501
CMD ["streamlit","run","app/dashboard.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true"]

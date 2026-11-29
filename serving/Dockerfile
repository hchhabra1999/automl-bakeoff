FROM python:3.12-slim
RUN pip install --no-cache-dir fastapi==0.115.* uvicorn==0.32.* scikit-learn==1.9.1 pandas numpy joblib google-cloud-storage
WORKDIR /app
COPY app.py .
ENV AIP_HTTP_PORT=8080
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${AIP_HTTP_PORT}"]

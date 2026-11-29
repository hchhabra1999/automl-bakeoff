FROM python:3.12-slim
RUN pip install --no-cache-dir scikit-learn==1.9.1 pandas pyarrow db-dtypes numpy joblib \
    google-cloud-bigquery google-cloud-aiplatform google-cloud-storage
WORKDIR /app
COPY bakeoff /app/bakeoff
ENV PYTHONPATH=/app

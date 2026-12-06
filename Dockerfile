# Hosted dashboard (Railway). Data comes from deploy/, built by scripts/10_build_deploy_bundle.py
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# rasterio's wheel bundles GDAL but links the system libexpat, missing from slim
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-dashboard.txt .
RUN pip install -r requirements-dashboard.txt

COPY configs configs
COPY src src
COPY dashboard dashboard
COPY deploy/outputs outputs
COPY deploy/preview data/preview

EXPOSE 8501
CMD streamlit run dashboard/app.py \
    --server.port ${PORT:-8501} --server.address 0.0.0.0 \
    --server.headless true --browser.gatherUsageStats false

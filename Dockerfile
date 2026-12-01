# One image for both the web app (default) and the API.
# Build AFTER running prepare_data.py (and optionally build_index.py / fine-tuning),
# because the image includes data/processed, data/index and models/.
#
#   docker build -t helpdesk-copilot .
#   docker run -p 7860:7860 --env-file .env helpdesk-copilot          # web app  -> http://localhost:7860
#   docker run -p 8000:8000 --env-file .env helpdesk-copilot \
#       uvicorn api.main:app --host 0.0.0.0 --port 8000                # API      -> http://localhost:8000/docs
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface PORT=7860
WORKDIR /app

# CPU-only PyTorch keeps the image ~1.5 GB smaller than the default GPU build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Hugging Face Spaces runs containers as a non-root user
RUN useradd -m -u 1000 user && chown -R user /app
USER user

EXPOSE 7860 8000
HEALTHCHECK CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"7860\")}')" || exit 1
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true"]

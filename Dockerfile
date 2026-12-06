FROM python:3.12-slim-bookworm AS dependencies

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Install the CPU wheel explicitly to keep GPU libraries out of the demo image.
COPY requirements.txt requirements-app.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu' \
    && pip install --no-cache-dir -r requirements-app.txt

FROM dependencies AS demo
COPY app.py sequence_pilot.py pilot.py ./
COPY .streamlit/config.toml .streamlit/config.toml
COPY results/final/sequence_checkpoint.pt results/final/checkpoint.sha256 results/final/test_summary.json results/final/forecast_intervals.json results/final/demo_input.csv results/final/

USER 65532:65532
ENV HOME=/tmp
EXPOSE 8080
CMD ["sh", "-c", "exec python -m streamlit run app.py --server.headless=true --server.address=0.0.0.0 --server.port=${PORT:-8080} --server.fileWatcherType=none"]

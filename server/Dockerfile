# lmfs chat server -- CPU image by default (tiny/SLM). For GPU, switch
# the base to a CUDA PyTorch image and install the matching torch wheel;
# see docs/15-deploy-chat-server.md and docs/16-deployment-costs.md.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8000 \
    MODEL_CHECKPOINT=/models/last.pt TOKENIZER_PATH=/models/tokenizer.json

WORKDIR /app
COPY requirements.txt server/requirements-server.txt ./
# CPU-only torch keeps the image small; remove --index-url for CUDA builds.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements-server.txt

COPY src ./src
COPY server ./server
# Mount your checkpoint + tokenizer at /models (see docker-compose.yml).
# With no files mounted the container still starts -- in demo mode.
RUN useradd --create-home appuser && mkdir -p /models && chown -R appuser /app /models
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python3 -c "import urllib.request,os; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/health')" || exit 1
CMD ["sh", "-c", "if [ ! -f \"$MODEL_CHECKPOINT\" ]; then unset MODEL_CHECKPOINT TOKENIZER_PATH; echo 'No checkpoint at /models -- starting in DEMO mode'; fi; exec uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

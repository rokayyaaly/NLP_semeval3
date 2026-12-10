FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
# Bake the model into the image so a restarted replica is ready in seconds (no download at start-up).
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Rokayya/xlmr-semeval2027-task3-subtask2-sv')"
COPY --chown=user app.py .

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]

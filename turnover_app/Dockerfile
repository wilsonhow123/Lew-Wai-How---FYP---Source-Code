# Hugging Face Space (Docker). Put this file in the root of the Space, next to the backend and frontend folders.
FROM python:3.12.15

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    PRELOAD_MODELS=0

# Hugging Face runs the container as user 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# 1. CPU version of torch (the default wheel is a very large CUDA build)
RUN pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu

# 2. The other packages (versions are the same as the notebook)
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

# 3. spaCy English model
RUN python -m spacy download en_core_web_sm

# 4. Download the two Hugging Face models now, so the first user does not wait for them
RUN python - <<'PY'
from transformers import pipeline
from sentence_transformers import SentenceTransformer
pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
SentenceTransformer("all-MiniLM-L6-v2")
PY

# 5. The application
COPY --chown=user backend backend
COPY --chown=user frontend frontend
RUN chown -R user:user /home/user
USER user

WORKDIR /home/user/app/backend
EXPOSE 7860
CMD ["python", "-m", "waitress", "--listen=0.0.0.0:7860", "--threads=4", "app:app"]

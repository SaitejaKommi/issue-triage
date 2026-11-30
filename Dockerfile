FROM python:3.12-slim
ARG DORA_SHA=33230f4089f6ef5154271ed78eb3b02c5fdc8f6e
ARG ML=0
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# History is needed to search a closed issue against the code from before its fix.
RUN git init -q /dora && git -C /dora remote add origin https://github.com/dora-rs/dora \
    && git -C /dora fetch -q origin "$DORA_SHA" && git -C /dora checkout -q FETCH_HEAD

WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# --build-arg ML=1 adds hybrid retrieval (much larger image; also set RETRIEVER=hybrid).
RUN if [ "$ML" = "1" ]; then pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-ml.txt; fi
COPY triage ./triage
COPY data/cases.jsonl ./data/cases.jsonl

RUN useradd --create-home app && chown -R app /app /dora
USER app
ENV DORA_REPO=/dora PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn triage.api:app --host 0.0.0.0 --port ${PORT:-8000}"]

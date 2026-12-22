FROM python:3.13-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --user-group --create-home bench
COPY requirements-linux.lock ./
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-linux.lock && pip check

FROM base AS artifacts
COPY bench/ ./bench/
RUN mkdir -p .cache results && chown bench:bench .cache results
USER bench
RUN python -m bench.prepare
RUN python -m bench.evaluate && python -m bench.experiment

FROM base AS runtime
COPY --from=artifacts /app/bench ./bench
COPY --from=artifacts /app/.cache ./.cache
COPY --from=artifacts /app/results ./results
COPY web/ ./web/
USER bench
ENV PORT=8765
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health',timeout=4).close()"
CMD ["sh", "-c", "exec python -m uvicorn bench.api:app --host 0.0.0.0 --port \"$PORT\" --workers 1 --limit-concurrency 24 --no-access-log"]

ARG BASE_IMAGE=python:3.12-alpine
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    IROOM_HOST=0.0.0.0 \
    IROOM_PORT=8765 \
    IROOM_DATA=/data

WORKDIR /app

COPY server ./server
COPY web ./web

RUN mkdir -p /data

VOLUME ["/data"]
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python3 -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + (os.getenv('IROOM_PORT') or '8765') + '/', timeout=3).read(1)"

CMD ["python3", "-m", "server"]

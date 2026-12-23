FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY trustfed ./trustfed
RUN useradd -r -u 10001 trustfed && mkdir /data && chown trustfed /data
USER trustfed
ENV TRUSTFED_DB=/data/trustfed.db TRUSTFED_HOST=0.0.0.0 TRUSTFED_PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/healthz')" || exit 1
CMD ["python", "-m", "trustfed"]

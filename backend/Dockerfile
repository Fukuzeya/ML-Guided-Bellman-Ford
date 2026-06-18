# SafeAir-ZW backend image. Numba/llvmlite/scipy/sklearn wheels are large, so deps are a separate
# layer to maximise cache reuse. Behind a TLS-intercepting proxy the build host may need pip trusted
# hosts; they are harmless on a clean network.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_TRUSTED_HOST="pypi.org files.pythonhosted.org"

WORKDIR /app

# Build tooling for any source wheels (kept minimal).
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --trusted-host pypi.org --trusted-host files.pythonhosted.org

COPY . .

EXPOSE 8000
# API lands at P4; until then this image is used for the worker and CLI sweeps.
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.12-slim

ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app
COPY . .
RUN pip install --no-cache-dir .

# Optional build check:
# RUN pip install --no-cache-dir ".[dev]" && pytest -m loop1

ENTRYPOINT ["kane3d"]
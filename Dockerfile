# CPU-only image for reproducible demo runs (owner: Member 6 / integrator).
FROM python:3.11-slim

WORKDIR /app

# System deps occasionally needed by scientific wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install the pinned dependency set first for better layer caching.
COPY requirements.lock ./
# NOTE: uncomment once requirements.lock is filled with pinned versions.
# RUN pip install --no-cache-dir -r requirements.lock

COPY . .
# [ui] pulls in streamlit for the `dashboard` compose service.
RUN pip install --no-cache-dir -e .[ui]

# Default: run the reproducible demo on CPU with a fixed seed.
CMD ["python", "scripts/demo.py", "--seed", "42"]

# Single CPU image for the whole pipeline (Member 6 / integrator).
#
# One image, used by BOTH compose services:
#   - `demo`      runs scripts/demo.py once (fits the detector, writes reports)
#   - `dashboard` serves the Streamlit app, reading what `demo` produced
#
# So a single `docker compose up` builds this image once, runs the demo, then
# starts the dashboard on http://localhost:8501. Installs the pinned, tested
# versions from requirements.lock for reproducibility.
FROM python:3.11-slim

WORKDIR /app

# System deps occasionally needed by scientific wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# 1) torch first, from the CPU wheel index (not published as +cpu on PyPI).
RUN pip install --no-cache-dir torch==2.13.0 \
        --index-url https://download.pytorch.org/whl/cpu

# 2) the rest of the pinned stack (includes streamlit for the dashboard).
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

# 3) the package itself.
COPY pyproject.toml README.md ./
COPY bfp ./bfp
COPY scripts ./scripts
COPY configs ./configs
RUN pip install --no-cache-dir -e . --no-deps

EXPOSE 8501

# Default command is the demo; compose overrides it for the dashboard service.
CMD ["python", "scripts/demo.py", "--seed", "42"]
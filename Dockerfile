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
# unbuffered output: logs reach `docker logs` (and the dashboard's Demo control page) live
ENV PYTHONUNBUFFERED=1

# System deps occasionally needed by scientific wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# 1) torch first, from the CPU wheel index (not published as +cpu on PyPI).
RUN pip install --no-cache-dir torch==2.13.0 \
        --index-url https://download.pytorch.org/whl/cpu

# 2) the rest of the pinned stack (includes streamlit for the dashboard and SDV +
#    matplotlib for the synthetic-data step; there is no separate synth image).
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

# 2b) the Docker command-line client ONLY (no daemon), for the `ops` service:
#     it reports container status + logs and runs the dashboard's Reset action.
#     Only `ops` gets the Docker socket mounted; in every other container the
#     binary cannot reach a Docker daemon. Official static build, ~40 MB.
ARG DOCKER_CLI_VERSION=27.3.1
RUN python - <<'EOF'
import io, os, platform, tarfile, urllib.request
arch = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}[
    platform.machine().lower()]
version = os.environ["DOCKER_CLI_VERSION"]          # the ARG above
url = f"https://download.docker.com/linux/static/stable/{arch}/docker-{version}.tgz"
with urllib.request.urlopen(url) as r:
    tgz = tarfile.open(fileobj=io.BytesIO(r.read()), mode="r:gz")
member = tgz.getmember("docker/docker")
member.name = "docker"
tgz.extract(member, "/usr/local/bin")
print("installed docker CLI from", url)
EOF
RUN docker --version

# 3) the package itself.
COPY pyproject.toml README.md ./
COPY bfp ./bfp
COPY scripts ./scripts
COPY configs ./configs
# Streamlit reads .streamlit/config.toml from the working directory
COPY .streamlit ./.streamlit
# raw-data provenance (sources + SHA-256) shown on the dashboard's Reproduce page;
# the raw files themselves stay out of the image
COPY data/raw/MANIFEST.json ./data/raw/MANIFEST.json
RUN pip install --no-cache-dir -e . --no-deps

EXPOSE 8501

# Default command is the demo; compose overrides it for the dashboard service.
CMD ["python", "scripts/demo.py", "--seed", "42"]
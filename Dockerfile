FROM python:3.12-slim

# System libs for Pillow / OpenCV / onnxruntime image decoding.
# eMudhra/emSign (discuss.python.org/t/109576): distrust emSign ECC Root CA - G3
# and the Comodo AAA cross-sign root. pip < 26.2.2 also trusts its own bundle.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgl1 libglib2.0-0 libgomp1 \
    && sed -i \
        -e 's|^mozilla/emSign_ECC_Root_CA_-_G3|!mozilla/emSign_ECC_Root_CA_-_G3|' \
        -e 's|^mozilla/Comodo_AAA|!mozilla/Comodo_AAA|' \
        /etc/ca-certificates.conf \
    && update-ca-certificates --fresh >/dev/null \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The base image has no `git`, so hatch-vcs/setuptools-scm can't derive the
# version from history — hand it in via the VERSION build arg (the release tag,
# sans "v"). Defaults to 0.0.0 for local `docker compose` builds.
ARG VERSION=0.0.0
ENV SETUPTOOLS_SCM_PRETEND_VERSION=${VERSION}
# GPU=1 builds the CUDA variant (published as :<version>-gpu): [gpu] instead of
# [faces] (onnxruntime-gpu for CPU onnxruntime, plus NVML for the GPU lease), and
# the CUDA and cuDNN runtime libraries as NVIDIA's pip wheels, so the base image
# stays python-slim. It needs the NVIDIA container runtime and a driver for the
# CUDA major onnxruntime-gpu targets. The default (0) is the CPU image.
ARG GPU=0

COPY . /app

# Hash-pinned wheel so the base image's pip cannot swap the upgrade in transit.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
        "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70" \
    && if [ "$GPU" = "1" ]; then \
        python -m pip install "certifi>=2026.10.19" ".[server,cli,gpu]" "onnxruntime-gpu[cuda,cudnn]" \
        # insightface requires CPU onnxruntime, which shares onnxruntime-gpu's
        # module directory and wins: drop it and lay the GPU build back down.
        && python -m pip uninstall -y onnxruntime \
        && python -m pip install --force-reinstall --no-deps onnxruntime-gpu \
        && python -c "import onnxruntime as o, sys; sys.exit('CUDA EP missing' if 'CUDAExecutionProvider' not in o.get_available_providers() else 0)"; \
    else \
        python -m pip install "certifi>=2026.10.19" ".[server,cli,faces]"; \
    fi

# Run unprivileged (uid/gid 1000, the usual first host user, as argus-lens does), so the
# bind-mounted caches, dataset and export folder stay writable without a chown. Caches live
# under HOME: compose mounts them at /home/curator/*. The suite file's group (8120) comes
# from compose's group_add.
RUN groupadd --gid 1000 curator \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/curator --shell /usr/sbin/nologin curator \
    && mkdir -p /home/curator/.cache/argus_curator /home/curator/.cache/huggingface /home/curator/.insightface \
    && chown -R curator:curator /home/curator
ENV HOME=/home/curator
USER curator

EXPOSE 8101
CMD ["argus-curator", "serve", "--host", "0.0.0.0", "--port", "8101", "--cors"]

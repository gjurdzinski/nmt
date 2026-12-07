# TensorFlow 1.15 (Python 3.6) with Jupyter: the code uses tf.contrib, which
# was removed in TF 2. The image is amd64-only; on Apple Silicon it runs
# through Docker Desktop's Rosetta emulation.
# GPU (Linux + NVIDIA): build with --build-arg TF_TAG=1.15.5-gpu-py3-jupyter
ARG TF_TAG=1.15.5-py3-jupyter
FROM tensorflow/tensorflow:${TF_TAG}

RUN pip install --no-cache-dir tqdm==4.64.1

WORKDIR /workspace

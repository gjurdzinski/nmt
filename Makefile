IMAGE      ?= nmt-tf1
TF_TAG     ?= 1.15.5-py3-jupyter
DOCKER_GPU ?=
PORT       ?= 8888
DATA_DIR   := data/iwslt15.en-vi

DOCKER_RUN = docker run --rm --platform linux/amd64 $(DOCKER_GPU) -e TF_CPP_MIN_LOG_LEVEL=2 \
	-v "$(CURDIR)":/workspace -w /workspace $(IMAGE)

# Tiny model, a handful of training steps and one evaluation on tst2013.
define SMOKE_TEST
import os, warnings
warnings.filterwarnings('ignore')
import tensorflow as tf
from tensorflow.python.util import deprecation
deprecation._PRINT_DEPRECATION_WARNINGS = False
tf.logging.set_verbosity(tf.logging.ERROR)
import hyper_params, model_wrapper
os.makedirs('/tmp/nmt_smoke', exist_ok=True)
hp = hyper_params.get_hparams(
    num_units=64, embeddings_size=64, num_layers=2, infer_helper='greedy',
    checkpoints_path='/tmp/nmt_smoke/ckpt',
    eval_filename='/tmp/nmt_smoke/translations')
model = model_wrapper.NMTModel(hp)
model.train(num_epochs=1, eval_every=10**9, train_part=0.002)
print('Smoke test OK')
endef
export SMOKE_TEST

.DEFAULT_GOAL := help
.PHONY: help data docker-build figures smoke demo notebook train clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

data: ## Download IWSLT'15 en-vi into data/ and build vocabularies
	scripts/download_data.sh $(DATA_DIR)

docker-build: ## Build the TensorFlow 1.15 Docker image
	docker build --platform linux/amd64 --build-arg TF_TAG=$(TF_TAG) -t $(IMAGE) .

figures: data ## Regenerate README figures from saved results (runs natively via uv, no TF)
	uv run --no-project --with matplotlib --with nbconvert --with ipykernel \
		jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb

smoke: data docker-build ## Sanity check in Docker: tiny model, few steps + eval (<1 min)
	$(DOCKER_RUN) python -c "$$SMOKE_TEST"

demo: data docker-build ## Execute notebooks/example_run.ipynb in Docker (small model, ~20 min on CPU)
	$(DOCKER_RUN) jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=-1 notebooks/example_run.ipynb

notebook: data docker-build ## Start Jupyter with TF 1.15 at http://127.0.0.1:8888
	docker run --rm -it --platform linux/amd64 $(DOCKER_GPU) -p 127.0.0.1:$(PORT):8888 \
		-v "$(CURDIR)":/workspace -w /workspace $(IMAGE) \
		jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root --notebook-dir=/workspace

train: data docker-build ## Reproduce the original experiments (train.py); many hours, GPU recommended
	mkdir -p check_no_attention
	$(DOCKER_RUN) python train.py

clean: ## Remove downloaded data and checkpoints
	rm -rf data checkpoints check_*

# Neural Machine Translation with Attention (Vietnamese → English)

![TensorFlow 1.x](https://img.shields.io/badge/TensorFlow-1.x-FF6F00?logo=tensorflow&logoColor=white)
![Python 3.6](https://img.shields.io/badge/Python-3.6-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue)

A sequence-to-sequence translation model with a bidirectional LSTM encoder and Luong attention, written in TensorFlow 1.x.
Trained on the IWSLT'15 TED-talk corpus, it reaches **23.6 BLEU** on the `tst2013` test set when translating Vietnamese to English.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training_curves_dark.png">
  <img alt="Training curves: test BLEU rises from 1.2 after epoch 1 to 23.6 after epoch 12, training loss falls from 121 to 36, and the SGD learning rate decays from 1.0 in steps after step 15,000." src="assets/training_curves.png">
</picture>

This project was originally developed in 2018, following the [TensorFlow NMT tutorial](https://github.com/tensorflow/nmt).
The training run in [`results/`](results) dates from January 2018.

> [!NOTE]
> All of the original code (model, data pipeline, training and evaluation) was written by hand in 2018. The exception is
> the BLEU scripts, which were copied from tensorflow/nmt. In 2026 the project was made presentable with the help of AI:
> minor bug fixes, this README, the figures, the notebooks, and the Docker and Makefile setup. Apart from those fixes,
> the model code is unchanged; see [Notes](#notes-and-limitations).

## Results

| | |
|---|---|
| Data | [IWSLT'15 English–Vietnamese](https://nlp.stanford.edu/projects/nmt/): 133k training sentence pairs from TED talks |
| Direction | Vietnamese → English |
| Test BLEU (`tst2013`) | **23.6**, or 23.8 after collapsing repeated output tokens |
| Encoder | 2 bidirectional LSTM layers, 512 units per direction (the 4 forward and backward states initialize the 4 decoder layers) |
| Decoder | 4-layer LSTM, 512 units, Luong (multiplicative) attention, greedy decoding |
| Embeddings / vocab | 512-d; vocabularies of 24,350 Vietnamese and 30,000 English tokens |
| Training | SGD, learning rate 1.0, decayed ×0.8 every 2k steps after step 15k; batch 32; dropout 0.2; gradients clipped at 5 |
| Training time | 12 epochs, about 14.5 hours on the original hardware |

The full log is in [`results/training_log.txt`](results/training_log.txt), and the model's translations of the test set are in
[`results/tst2013_translations.en`](results/tst2013_translations.en). Scoring that file again with the repository's BLEU code gives 23.56
([`notebooks/results.ipynb`](notebooks/results.ipynb)).

### Sample translations

A random sample (fixed seed, not cherry-picked) of test sentences with 6–20 tokens:

| Source (vi) | Reference (en) | Model output (en) |
|---|---|---|
| Và sau một vài tháng, tôi nhận ra rằng em khác biệt. | And after a few months went by, I realized that he was different. | And after a few months, I realized that I was different. |
| "Trước khi tôi chết, tôi muốn thành kị binh của ai đó" | "Before I die, I want to be someone's cavalry." | "Before I die, I want to be somebody's ass." |
| hãy tìm đọc cuốn sách của bà ấy. | Just go and read her book. | Go find her book. |
| Tôi im miệng, và lắng nghe họ. " | I shut up, and listen to them. " | I was blind, and I listen to them. " |
| Họ sẽ bị ngập ngụa trong phân ngựa. | They were already drowning in manure. | They'd be overwhelmed in the horse. |
| Chẳng có cửa sổ đủ lớn mà chui lọt. | There were no windows large enough to climb through. | There's not enough big windows that go out. |

### BLEU by sentence length

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bleu_by_length_dark.png">
  <img alt="Test BLEU by source sentence length: 30.7 for 1–10 tokens, 25.9 for 11–20, 24.3 for 21–30, 22.3 for 31–40, 23.8 for 41–50 and 20.9 for 51 or more tokens; 23.6 over all sentences." src="assets/bleu_by_length.png">
</picture>

Quality drops as sentences get longer, from 30.7 BLEU for sentences of up to 10 tokens to 20.9 for those over 50 tokens.

## Model

```mermaid
flowchart LR
    src["Vietnamese tokens"] --> semb["Source embeddings"]
    semb --> enc["Bidirectional LSTM encoder"]
    enc -- "all hidden states" --> att["Luong attention"]
    enc -- "final states" --> dec["LSTM decoder"]
    prev["Previous English token"] --> temb["Target embeddings"] --> dec
    dec -- "query" --> att
    att -- "context vector" --> dec
    dec --> proj["Projection + softmax"] --> out["Next English token"]
```

Everything is configured through [`hyper_params.py`](hyper_params.py). The main options:

| Option | Values | Meaning |
|---|---|---|
| `attention` | `luong`, `bahdanau`, `none` | Multiplicative or additive attention, or a plain encoder-decoder |
| `bidirectional_encoder` | `True`, `False` | Bidirectional or unidirectional encoder |
| `bi_reduce` | `layers`, `units` | Split the layers (`layers`) or the units (`units`) between the forward and backward directions |
| `num_layers`, `num_units`, `embeddings_size` | ints | Model size |
| `optimizer` | `adam`, `gd` | Adam, or SGD with optional staircase decay (`decay_factor`, `decay_steps`, `start_decay_step`) |
| `dropout`, `max_gradient_norm` | floats | Regularization and gradient clipping |
| `infer_helper` | `greedy`, `sample` | Decoding strategy |
| `src_max_len`, `tgt_max_len` | ints | Truncate training sentences to this many tokens |

## Quickstart

Prerequisites:

* [Docker](https://docs.docker.com/get-docker/). The code needs TensorFlow 1.15, which only ships for amd64. On Apple
  Silicon it runs through Docker Desktop's Rosetta emulation (tested on an M4 Pro).
* [uv](https://docs.astral.sh/uv/), only for `make figures`.
* `curl` and `python3`, for downloading the data.

```bash
make data       # download IWSLT'15 en-vi (~10 MB) and build vocabularies
make figures    # regenerate the README figures from the saved results (no TensorFlow needed)
make smoke      # <1 min sanity check of training and evaluation in Docker
make demo       # run notebooks/example_run.ipynb: train a small model (~20 min on CPU)
make notebook   # Jupyter with TensorFlow 1.15 at http://127.0.0.1:8888
make train      # reproduce the original experiments (many hours; GPU recommended)
```

Run `make` with no arguments to list the targets.

### Notebooks

* [`notebooks/results.ipynb`](notebooks/results.ipynb) analyses the original run and draws the figures above: training
  curves, BLEU scored again, BLEU by sentence length and sample translations.
* [`notebooks/example_run.ipynb`](notebooks/example_run.ipynb) is an end-to-end example of the API. It configures a small model,
  trains it on half an epoch, evaluates it, and translates sentences next to the original model's output. On a laptop
  CPU this takes about 20 minutes and reaches 1.7 BLEU, enough to show the pipeline working but not a usable model.

### Reproducing the original experiments

`make train` runs [`train.py`](train.py), which trains the two configurations from the original project one after the other:

1. a baseline without attention (unidirectional encoder, Adam, 7 epochs), and
2. the attention model above (12 epochs).

The log in `results/` comes from the second one; the baseline's log was not kept. The attention model took about
70 minutes per epoch on the original 2018 hardware; training it on a CPU is impractical. On a Linux machine with an NVIDIA GPU you can try the GPU image; this is
untested, and TF 1.15 is built for CUDA 10.0, so recent GPUs may not be supported:

```bash
make train TF_TAG=1.15.5-gpu-py3-jupyter DOCKER_GPU="--gpus all"
```

## Project structure

| Path | Contents |
|---|---|
| [`model.py`](model.py) | Graph construction: embeddings, (bi)LSTM encoder, attention decoder, loss and optimizer |
| [`model_wrapper.py`](model_wrapper.py) | `NMTModel`: builds the training and inference graphs, runs the training loop and evaluation (decoding + BLEU) |
| [`dataset_utils.py`](dataset_utils.py) | `tf.data` input pipelines: tokenization, vocabulary lookup, length filtering, padded batching |
| [`hyper_params.py`](hyper_params.py) | Default hyperparameters and data paths |
| [`train.py`](train.py) | Entry point that runs the original experiments |
| [`bleu.py`](bleu.py), [`eval_utils.py`](eval_utils.py) | BLEU computation, from [tensorflow/nmt](https://github.com/tensorflow/nmt) |
| [`utils.py`](utils.py) | Timestamped logging helper |
| [`results/`](results) | Training log and test-set translations from the original run |
| [`notebooks/`](notebooks) | Results analysis and the end-to-end example |
| [`scripts/`](scripts) | Data download and vocabulary building |
| [`Makefile`](Makefile), [`Dockerfile`](Dockerfile) | Setup and run targets; the TensorFlow 1.15 image |

## Notes and limitations

* **TensorFlow 1.x snapshot.** The code uses `tf.contrib.seq2seq`, which was removed in TensorFlow 2. Rather than port it,
  the project runs in the official TF 1.15 Docker image. When it was revived in 2026 with AI assistance, three small
  code changes were made:
  * the data path is configurable, through the `NMT_DATA_PATH` environment variable (default `data/iwslt15.en-vi/`);
  * a crash at the start of training is fixed (`b1, b2 = 0.0`);
  * a reference to the undefined `self.train_loss` is fixed (this code only runs when gradient clipping is disabled).
* **BLEU** is the tokenized corpus BLEU from the TensorFlow NMT tutorial, computed on Moses-tokenized text. It is not
  directly comparable with detokenized sacreBLEU scores. Evaluation decodes full batches of 16 sentences only, so it
  scores the first 1,264 of the 1,268 test sentences.
* **Data.** `make data` downloads from Stanford NLP and falls back to a
  [GitHub mirror](https://github.com/stefan-it/nmt-en-vi) of the same files if the server is down. It builds vocabularies of
  words that occur at least 5 times (7,709 Vietnamese, 17,191 English), the same size as the official ones. The original run used
  larger custom vocabularies, so a rerun won't reproduce it exactly. The data (TED talk transcripts, licensed
  CC BY-NC-ND by TED) is not included in the repository.

## References

* D. Bahdanau, K. Cho, Y. Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015.
  [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
* M.-T. Luong, H. Pham, C. D. Manning. *Effective Approaches to Attention-based Neural Machine Translation.* EMNLP 2015.
  [arXiv:1508.04025](https://arxiv.org/abs/1508.04025)
* M.-T. Luong, E. Brevdo, R. Zhao. *Neural Machine Translation (seq2seq) Tutorial.* 2017.
  [github.com/tensorflow/nmt](https://github.com/tensorflow/nmt)
* M.-T. Luong, C. D. Manning. *Stanford Neural Machine Translation Systems for Spoken Language Domains.* IWSLT 2015.
  [nlp.stanford.edu/projects/nmt](https://nlp.stanford.edu/projects/nmt/)

## License

[MIT](LICENSE). `bleu.py` and `eval_utils.py` are copied from [tensorflow/nmt](https://github.com/tensorflow/nmt) and are
licensed under Apache 2.0.

# Reproducing the NanoDLLM paper

[**NanoDLLM: Comparing Training Recipes for Small Masked Diffusion Language Models**](https://github.com/dll-wu/nanodllm/releases/download/paper-2026-12-22/NanoDLLM.pdf)

Taiqi He and Zhenzhong Lan · Westlake University · December 22, 2026

## Verify the figures and tables on CPU

From the repository root, with Python 3.11+ and NumPy, run

```sh
python -m paper.companion --check
```

The command checks the input hashes, recomputes the statistics and verifies all 85 TeX files against the December 22, 2026 preprint. The collection covers ten figures and 22 tables, followed by historical supplements. To write the exhibits and unrounded `statistics.json`, run `python -m paper.companion --output build/paper-results`. No weights, training data, or network connection are needed. [Results and uncertainty](results.md) · [SHA-256 manifest](companion/manifest.json)

## Train a reference profile

The [catalog](training.md) covers the original development, full-sequence and block-transfer runs. For the main block comparison it supplies scratch and 10/30 runs. The [component recipes](../recipes/components/README.md) also train the 16-seed mask-layout confirmation at 20M and the earlier pilots. Results for the later block 20/20 follow-up and four-seed confirmation at 135M ship as measurements.

Use the frozen profiles to repeat a training stage with its recorded model, optimizer, token budget, seeds and rank count. Supply the pinned ClimbMix shards and tokenizer locally. For example, with the NanoDLLM commands installed and a CUDA BF16 device available, the following trains the 59M full-sequence scratch arm. [Corpus and tokenizer setup](data.md) · [Frozen profiles](profiles/)

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nanodllm-recipes list --group full-adamw --checkpoints
nanodllm-recipes launch full-d8-scratch \
  --corpus data/climbmix --tokenizer data/climbmix-tokenizer \
  --run-dir runs/full-d8-scratch
```

Use `materialize` in place of `launch` to inspect the resolved config and its digest before training. For a conversion, train the listed AR parent first or supply its verified checkpoint. A new fit produces its own checkpoint and measurements. The training guide gives the parent arguments and rank requirements for each series. [Training guide](training.md) · [Checkpoint identities](checkpoints.md)

For evaluation, the corpus panel identifies the held-out inputs, and the two task manifests specify the task roster and generation panel. The release notes record the source revisions and checks for this edition. [Corpus panel](panels/corpus-v1.json) · [Task roster](tasks/core21.json) · [Generation panel](tasks/generation32.json) · [Release notes](release.md)

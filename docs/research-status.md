# Scientific scope

The December draft asks which training changes help small masked diffusion models, how to evaluate them for block generation, and how much of a fixed budget to spend on autoregressive (AR) pretraining. The [results guide](../paper/results.md) maps each comparison to its inputs and uncertainty estimates.

- **Training changes.** At 20M parameters we compare 11 changes with their own controls on the same documents. Some controls and AR parents are shared. The rows answer paired questions and have different training budgets.
- **Evaluation.** We score the same next token after the same gold prefix with one mask or masks to the block boundary. At 20M, calibrating the training noise range lowers loss under the block layout but raises it under the one-mask layout. The four-seed follow-up at 135M supports the block-end improvement and leaves the size of the interaction uncertain. Free generation measures stopping separately.
- **Budget allocation.** In block training, spending 10 of 40 tokens per counted parameter on AR improves block-end next-token loss over scratch training at each tested size. Spending 20 instead of 10 changes the ranking across sizes and metrics. A separate six-size study uses full-sequence attention and AdamW. Differences between the two studies cannot isolate the effect of Muon or block attention.

The [training guide](../paper/training.md) lists runnable profiles. The [release notes](../paper/release.md) distinguish software checks from measurements of previously trained models.

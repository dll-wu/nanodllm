# Reproducing the NanoDLLM results

This companion follows the **December 22, 2026 preprint**. From the checkout, Python 3.11+ and NumPy can rebuild the numerical exhibits offline. No checkpoint, trainer, dataset download or GPU is needed.

```sh
python -m paper.companion --check
python -m paper.companion --output build/paper-results
```

The first command verifies all input hashes, recomputes the statistics and checks the 85 TeX files against the [manifest](companion/manifest.json). The second also writes those files and `statistics.json` with unrounded results. To typeset the standalone collection, use pdfLaTeX with TikZ, Times, booktabs, geometry and natbib installed.

```sh
cd build/paper-results
pdflatex -no-shell-escape -halt-on-error companion.tex
pdflatex -no-shell-escape -halt-on-error companion.tex
```

## Reading the results

A negative change in bits per byte (BPB) favors the candidate over its paired control. **One mask** means appending a single mask after a reference prefix. **To block end** means appending enough masks to fill the 32-token block. Both score only the next token, then append its gold value. Neither condition samples the text used as the next prefix.

At 20M parameters, the change from a fixed to a calibrated masking range raised next-token loss by 0.203 BPB with one mask and lowered it by 0.055 BPB with masks to the block end. The 135M follow-up found a similar block-end improvement (0.057 BPB). With four training seeds the interval for the layout interaction at 135M includes zero. The separate generation panel tests how often these models stop.

### Splitting 40 tokens per counted parameter

The columns give the allocation to AR pretraining and block diffusion. Values are block-end next-token BPB on the same 256 held-out documents. The 59M row averages three paired seeds. Each other row uses one. The lowest value in a row describes the tested settings only.

| Parameters | 0/40 | 10/30 | 20/20 |
| --- | ---: | ---: | ---: |
| 20M | 1.272 | 1.253 | **1.243** |
| 59M | 1.073 | 1.034 | **1.031** |
| 135M | 0.976 | **0.947** | 0.952 |
| 477M | 0.877 | **0.863** | 0.869 |

Table 3 also reports the one-mask and reconstruction scores. With one mask, 20/20 leads at every size. With either layout, both conversions have higher next-token loss than their own AR parents. The parents trained for 10 or 20 tokens per counted parameter. Tables 13 and 14 give paired differences and uncertainty. The study uses the same AR parent across conversion rates within a seed at 59M. Each seed has its own parent.

## Finding an exhibit

The [numerical snapshots](companion/data/) contain losses, byte counts, sample lengths, outcome counts and reduced summaries. The numbered exhibits follow the preprint. Later exhibits marked S preserve older development results, including the earlier 32-document screen.

| Draft displays | Question | Main inputs and reductions |
| --- | --- | --- |
| Table 1, Figure 1, Tables 8–10 | Which changes help at 20M? | [Paired losses](companion/confirmation.py) from `confirmation.json.gz`, component descriptions in `scope.json` and compute records in `components.json`. |
| Figure 2, Table 22 | Do these models stop at document endings? | [Length-matched comparisons](companion/followups.py) from `followups.json`. |
| Tables 2–3, 12–14, Figure 9 | How does the AR share transfer? | [Block comparisons](companion/intervals.py) from `block-losses.json` and `block.json`. Table 2 records the training settings. Table 3 adds causal parents from `followups.json`. |
| Table 4, Figure 4, Tables 15 and 21 | What changes in tasks and free generation? | [Task counts and draws](companion/tasks.py), `block.json` and `components.json`. Figure 4 includes numerical scores only. |
| Tables 5–6, Figure 5 | What was trained and how does caching work? | Study design, parameter counts, architecture schematic and `diagnostics.json` for cache and trainer checks. |
| Figures 3, 6–7, Table 7 | Which settings were tried at 20M? | [Development](companion/development.py) and [earlier grids](companion/historical.py). Figure 3 varies the AR share for full-sequence diffusion. The 37M architecture is a separate comparison. |
| Figure 8, Table 11 | Does AR initialization transfer in full-sequence training? | [Six-size AdamW study](companion/scaling.py) from `scaling.json`. The split is 20/20 versus scratch. |
| Tables 16–18 | Does the mask layout change the training effect? | [Confirmation](companion/confirmation.py) from paired losses and continuation lengths at 20M and 135M. |
| Figure 10, Tables 19–20 | How did the hypothesis arise? | [Two-seed pilot](companion/pilot.py) from `pilot.json`. The pilot and confirmation use different panels. |

## Reductions and uncertainty

**Prediction.** Bits per byte (BPB) pools negative log loss in nats over the scored bytes and divides by ln 2. A common next-token score uses gold left context. Conditional native reconstruction uses the model's trained attention pattern and fixed noise plans. AR causal BPB, full-sequence NELBO and block reconstruction have different targets or estimators. Within-depth TPP charges the parent and child for source positions. It does not measure padded views, dense FLOPs or wall time.

**Table 1.** All 142 checkpoints use the same 1,024 documents, 32,757 content tokens and 153,098 bytes. The scorer excludes the mask symbol from the output vocabulary. The 11 rows share some checkpoints. For each of 10,000 bootstrap draws, resample documents within the short and long strata, keeping candidate and control paired. For the first four rows, also resample the 16 paired training seeds. The other seven rows condition on the two or three fitted seeds. The reported one-sided value is the fraction of draws with a nonnegative change. Values below 0.001 are shown as such. These comparisons have no multiplicity adjustment.

**Figure 1 and Tables 16–18.** The confirmation keeps each pair's original output vocabulary, which excludes the mask symbol for the calibration pair and retains it for conversions. The layout interaction equals the block-end change minus the one-mask change. Pointwise 95% intervals use the 2.5th and 97.5th percentiles of 10,000 joint seed and document draws. A separate two-sided test enumerates sign flips of paired seed interactions. The four tests at 20M receive Holm correction. The 135M study repeats only calibration. Table 17 separates the cost of continuing instead of stopping from the cost of choosing the content token. Table 18 counts stops from output lengths on 128 separate prompts with two sampling seeds each. Repeated prompts across seeds are dependent.

**Figure 2 and Table 22.** For each prefix length from 192 to 255, the evaluation compared 16 complete documents and 16 continuing prefixes. Each position in a 32-token block occurs at two lengths. The snapshot contains checkpoint means by position for raw EOS probabilities, length-matched AUROC (half credit for ties) and the probability of drawing EOS at temperature 1 with top-p 0.9. The companion averages seeds and positions equally. These are one-step probabilities on reference text. Table 18 measures actual sampled continuations.

**Table 3.** We divide each causal parent's total loss in nats by log(2) and 38,504 target bytes on the same 256 documents as the diffusion models. Reconstruction uses its own corruption draws. All comparisons with the parent are descriptive.

**Block transfer.** The [intervals](companion/intervals.py) keep paired negative log losses and byte counts together in every draw. The current estimates use 2,000 document resamples within length groups at fixed checkpoints. The 59M model-size summary averages the three paired differences. The separate historical development records retain their own draw counts and ordering. In `statistics.json`, `common/legacy` means one mask, `common/block_end` means masks to the boundary, and `native/mean_eval_seeds` means reconstruction averaged over two noise plans.

**Tasks.** The primary protocol ranks options by mean-token conditional NELBO and uses gold-length, token-exact completion with full-block masking. Controls use summed ranking loss or sequential masked completion. Each of 21 fixed tasks receives equal weight. The raw mean is the average task accuracy. The centered mean averages (accuracy − baseline) / (1 − baseline). In each joint histogram, `correct` contains four binary outcomes per task, in task order. Both scratch scorers precede both conversion scorers. Scorer order is mean then sum for ranking, full-block then sequential for exact completion. The frequency `items` carries the multiplicity. The [task reduction](companion/tasks.py) makes 10,000 multinomial draws within dataset groups, sharing each draw across the two HellaSwag variants and all scorer controls. NumPy versions can draw different samples from the same seed. For exact replay, `task-draws.npz` stores the original NumPy 2.5.1 resamples as 10,000 rows of resampling counts per dataset and depth, with columns in lexicographic order of distinct joint score contributions. The companion applies those counts to the observed outcomes and recomputes the percentile endpoints. Calling `task_scores` without archived draws repeats the seeded sampling procedure with the installed NumPy. The fixed capped panel comprises 8,845 items per model and covers a subset of CORE.

**Generation.** Reference perplexity exponentiates mean reference-model log loss. Pooling tokens gives longer responses more weight. Table 20 also averages the response-level mean losses before exponentiating, giving every nonempty response equal weight. Empty completions contribute to the stop counts. Reference BPB pools nats over bytes and divides by ln 2. A lower perplexity can coincide with more repetition, as Figure 4 illustrates.

**Historical components.** `historical_component_contrasts` replays the older 32-document panel at fixed checkpoints. It is separate from `common_panel` (Table 1). The earlier controls, attention rules and document sample differ. Use the [evaluation protocol](../docs/evaluation.md) for new comparisons.

## Scope of reproduction

The companion recomputes comparisons from the retained observations. It uses recorded aggregates for some pilot intervals, historical measurements, runtimes and training costs. It contains no benchmark examples, prompts, generated passages, model weights or private run logs. The standalone TeX adapts column widths and pagination. [Training profiles](training.md) and [component examples](../recipes/components/README.md) describe the subset that can also be trained from source.

## Packaging

For standalone use, keep `paper/__init__.py` and the entire `paper/companion/` directory together. The companion reads its manifest, JSON snapshots, task resampling counts and TeX templates relative to its own package. To check the numerical reductions and the standalone command from the source checkout, run

```sh
python -m pytest -q tests/test_paper_results*.py
```

# December paper companion

The [December 22 preprint](https://github.com/dll-wu/nanodllm/releases/tag/paper-2026-12-22) updates the December 18 numerical companion (`5afe6a0`). It retains the trainer port from research revision `0a046040e47542040c332d3d1881ca522b83577e` and incorporates the scoring corrections through `9fbcb4281db0d193b2e28838ec9bd305119abc27`. The package and citation metadata identify this candidate as `1.0.0rc2`. The tag `paper-2026-12-22` identifies the manuscript and its supporting results. The software version is unchanged.

## Changes affecting comparisons

- Block prediction now keeps revealed tokens inside the bidirectional active block until it closes. The comparison command checks the `active-block-v2` protocol. Recompute both sides of an older comparison before using it with new scores.
- Reconstruction reports the loss on content tokens using the content byte denominator. The task adapter uses the same cropped context for all options. Specialized component checkpoints record data and tokenizer identities for export.
- The December numerical companion includes the shared 1,024-document screen, the mask-layout confirmations and the block 20/20 follow-up. The December 22 update adds 12 causal AR references and the length-matched stopping diagnostic. Figure 4 retains the numerical scores and omits example text. The earlier development tables appear separately. [Result coverage](results.md)

## Package contents

| Area | Public implementation and evidence |
| --- | --- |
| Training | `nanodllm-pretrain` runs the native trainer in `nanodllm.runtime`. Use `nanodllm-recipes` with the frozen profiles to select the paper's settings, token budgets, rank counts and parent checkpoints. [Training guide](training.md) |
| Optimizer | The paper block recipe uses the pinned nanochat Muon matrix update with separate embedding and readout groups. Its source and license travel with the package. The adapter verifies their hashes. See the [notices](../THIRD_PARTY_NOTICES.md). |
| Evaluation | The project supplies corpus panels, conditional and cached block scoring, task scoring, generation diagnostics and paired uncertainty. Panel fingerprints bind the comparison to specific inputs. |
| Evidence | The CPU companion rebuilds the paper displays from curated numerical data. It records where only aggregates survived. Checkpoint or tokenizer identities identify required artifacts independently of whether their bytes are distributed. |
| Distribution | Code, manifests, numerical summaries and TeX exhibits are eligible for the source distribution. The wheel includes the native runtime, installed paper assets and numerical companion. Data shards, full trainer pickles, model weights, local experiment logs and cluster operations stay outside both packages. |

## Source and asset provenance

The native runtime uses first-party model, attention, optimizer-adapter, data and evaluation code from the pinned research revision above. The nanochat optimizer and tokenizer training adaptation are covered by the [MIT notice](../THIRD_PARTY_NOTICES.md). The numerical companion ships derived losses, counts, statistical calculations and first-party figure sources. External benchmark items, corpus passages, generated excerpts, reference model files and the research tokenizer binaries are obtained separately according to the [data](data.md) and [task](../docs/generation-and-tasks.md) guides.

## Repeating the local checks

Run the lint, test and distribution checks from [packaging](../docs/architecture/packaging.md). The tiny corpus exercises CPU training, export, evaluation and fresh-parent initialization without external artifacts. The deterministic two-update CPU comparison with the pinned trainer produced identical model tensors for full-sequence AdamW and block Muon. Two-rank CPU training under Gloo resumed from step two and matched every tensor after four updates. A fresh AR parent initialized the diffusion child from both its trainer checkpoint and a portable export.

The GPU runs underlying the paper are historical measurements. Accelerator throughput, BF16 compilation, peak memory, NCCL and the large checkpoint replays require separate target-hardware qualification of this export. The checkpoint and data guides specify the material needed for those checks.

The companion verifies 85 TeX files covering ten figures, 22 tables and additional exhibits. The CPU quickstart checks a fresh two-update training run, generation, panel construction and scoring. The tokenizer and accelerator checks described above apply to the original training export.

## Maintaining the public export

For an update, identify the source revision, port the required numerical and public workflow changes, and compare tiny runs with that source under the same inputs, seeds and software. Review both source and wheel inventories. Keep scheduler scripts, workstation paths, private logs and workspace-specific configuration out of the release. If upstream optimizer code changes, update its pinned hash and attribution together. Re-run the numerical companion when measurements, display precision or uncertainty calculations change.

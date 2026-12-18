"""Corrected component comparisons and the matched-conversion-compute follow-up."""

import math
from functools import partial
from statistics import mean

from .formatting import bpb, bpb_delta, bpb_interval
from .tables import add_table

PAIRS = (
    ("BD3 optimized noise", "bd3_fixed", "bd3_optimized"),
    ("Fast-v2 construction", "block_fixed", "fastv2"),
    ("LLaDA 1 masking", "mdlm", "llada1"),
    ("Corrected curriculum", "new_fixed", "new_curriculum"),
)
LABELS = {
    "bd3_fixed": "BD3 fixed noise",
    "bd3_optimized": "BD3 optimized noise",
    "block_fixed": "Native fixed block",
    "fastv2": "Fast-v2 bundle",
    "mdlm": "Full MDLM",
    "llada1": "LLaDA 1 masking",
    "old_fixed": "Historical fixed + tail",
    "new_fixed": "Corrected fixed + tail",
    "old_curriculum": "Historical curriculum + tail",
    "new_curriculum": "Corrected curriculum + tail",
}


def render(data):
    outputs = {}
    table = partial(add_table, outputs, "components")
    common = data["common_panel"]
    scores = common["block_end_bpb"]
    earlier_rows = []
    for key, label in (
        ("fast_original", "Fast-v2, original control"),
        ("fast_revised", "Fast-v2, revised control"),
        ("matched_compute", "Fast-v2, matched FLOPs"),
        ("llada1", "LLaDA 1 masking"),
        ("adaptive", "Adaptive blocks"),
        ("wedlm", "WeDLM ordering"),
        ("efficient", "Efficient-DLM masking"),
    ):
        row = common["contrasts"][key]
        ids = row["seeds"]
        averages = [bpb(mean(scores[f"{row[arm]}-s{i}"] for i in ids)) for arm in ("control", "candidate")]
        changes = row["no_mask"]["block_end"]["delta_by_seed"]
        earlier_rows.append(
            [label, ", ".join(map(str, ids)), *averages, ", ".join(f"${bpb_delta(v)}$" for v in changes)]
        )
    table(
        "component-seed-replay",
        "Individual differences for Table~\\ref{tab:component-budget}.",
        ["Comparison", "Seeds", "Control", "Candidate", r"$\Delta$BPB by seed"],
        earlier_rows,
        "Scores average BPB across seeds. Differences use unrounded scores in seed order. The first two rows share a candidate and rows 2 and 3 share a control.",
        "llrrl",
    )

    pred = {}
    for row in data["predictive"]:
        if (
            row["panel"] == "fresh"
            and row["stratum"] == "all"
            and row["canvas"] == "block_end"
            and row["primary"]
            and row["phase"] != "main"
        ):
            key = row["model"], row["seed"]
            assert key not in pred
            pred[key] = row
    gen = {}
    for row in data["generation"]:
        if (
            row["panel"] == "fresh"
            and row["stratum"] == "all"
            and row["primary"]
            and row["phase"] != "main"
            and row["decoder"] in ("independent_k1_bl32", "independent_k4_bl32")
        ):
            key = row["model"], row["seed"], row["decoder"]
            assert key not in gen
            gen[key] = row
    assert len(pred) == 20 and len(gen) == 40

    overview, seeds = [], []
    for label, control, candidate in PAIRS:
        a, b = [pred[(control, s)] for s in (48, 49)], [pred[(candidate, s)] for s in (48, 49)]
        delta = [y["content_bpb"] - x["content_bpb"] for x, y in zip(a, b, strict=True)]
        contrast = data["contrasts"][candidate]
        assert all(abs(x - y) < 1e-12 for x, y in zip(delta, contrast["delta_a_minus_b_by_training_seed"], strict=True))
        lo, hi = contrast["paired_document_bootstrap_95"]
        overview.append(
            [
                label,
                bpb(mean(r["content_bpb"] for r in a)),
                bpb(mean(r["content_bpb"] for r in b)),
                bpb_delta(delta[0]),
                bpb_delta(delta[1]),
                bpb_interval(lo, hi),
            ]
        )
        for seed, x, y in zip((48, 49), a, b, strict=True):
            seeds.append(
                [
                    label,
                    str(seed),
                    bpb(x["content_bpb"]),
                    bpb(y["content_bpb"]),
                    bpb(x["native_bpb"]),
                    bpb(y["native_bpb"]),
                ]
            )
    table(
        "replication-refresh",
        "Corrected best-fit 20M component comparisons.",
        [
            "Candidate versus its control",
            "Control",
            "Candidate",
            r"$\Delta$, s48",
            r"$\Delta$, s49",
            "Document 95\\% interval",
        ],
        overview,
        "Common left-context BPB with a matched BL32 canvas; lower is better. Control/candidate columns average training seeds 48/49; differences are candidate minus control. The interval resamples documents jointly across these fitted seeds, not a training-population interval. Each row has its own matched control and budget; rows are not a common-cost leaderboard. This historical 32-document panel predates the 1,024-document comparison in Table~\\ref{tab:component-budget}.",
        "lrrrrr",
    )
    table(
        "replication-refresh-seeds",
        "Loss in bits per byte by training seed.",
        ["Comparison", "Seed", "Common ctrl.", "Common cand.", "Native ctrl.", "Native cand."],
        seeds,
        "Within each row, compare the candidate with its control. The common score is next-token loss with masks through the end of the 32-token block. The native score is the reconstruction bound under the model's own attention pattern, where available. Both models in the curriculum comparison finish with 2 TPP at fixed block length. The Fast-v2 pair omits this stage.",
        "lrrrrr",
    )
    generation_rows = []
    for model in LABELS:
        row = [LABELS[model]]
        for k in (1, 4):
            records = [gen[(model, seed, f"independent_k{k}_bl32")] for seed in (48, 49)]
            ppl = math.exp(mean(r["reference_nll"] for r in records))
            rep = mean(r["repeated_4_fraction"] for r in records)
            length = mean(r["content_tokens"] for r in records)
            row += [f"{ppl:.1f}", f"{100 * rep:.1f}", f"{length:.1f}"]
        generation_rows.append(row)
    table(
        "replication-refresh-generation",
        "Generation under independent commitment.",
        ["Model", "K1 PPL", "Rep.\\%", "Length", "K4 PPL", "Rep.\\%", "Length"],
        generation_rows,
        "BL32, temperature 1, top-p 0.9 and cap 256; fresh prompts, two proposals and training seeds 48/49. K is maximum committed tokens per forward. PPL is the geometric mean of each seed's pooled perplexity under a frozen 20M AR20 reference, not a semantic-quality score. Repeated four-gram fraction and length are arithmetic means; repetition excludes outputs shorter than four tokens. Lower PPL with different length or repetition is not an unconditional quality win.",
        "lrrrrrr",
    )
    compute = data["compute"]
    compute_pred, compute_gen = {}, {}
    for row in compute["predictive"]:
        if row["panel"] == "fresh" and row["stratum"] == "all" and row["canvas"] == "block_end" and row["primary"]:
            key = row["method"], row["seed"]
            assert key not in compute_pred
            compute_pred[key] = row
    for row in compute["generation"]:
        if (
            row["panel"] == "fresh"
            and row["stratum"] == "all"
            and row["primary"]
            and row["decoder"] in ("independent_k1_bl32", "independent_k4_bl32")
        ):
            key = row["method"], row["seed"], row["decoder"]
            assert key not in compute_gen
            compute_gen[key] = row
    training = {(r["method"], r["seed"]): r for r in compute["training"]}
    assert len(training) == len(compute["training"]) == len(compute_pred) == 4
    assert len(compute_gen) == 8
    cost_rows, sample_rows = [], []
    for method, label in (("fixed", "Fixed BL32"), ("fastv2", "Fast-v2")):
        for seed in (48, 49):
            train = training[method, seed]
            endpoint = "revised_fixed" if method == "fixed" else "short_fastv2"
            cost_rows.append(
                [
                    label,
                    str(seed),
                    f"{train['child_tpp']:.3f}",
                    str(train["steps"]),
                    f"{train['estimated_flops'] / 1e16:.4f}",
                    f"{train['training_minutes']:.2f}",
                    bpb(scores[f"{endpoint}-s{seed}"]),
                ]
            )
        for k in (1, 4):
            records = [compute_gen[method, seed, f"independent_k{k}_bl32"] for seed in (48, 49)]
            record = {
                "method": method,
                "k": k,
                "geometric_mean_ppl": math.exp(mean(r["reference_nll"] for r in records)),
                "mean_repeat4": mean(r["repeated_4_fraction"] for r in records),
                "mean_content_tokens": mean(r["content_tokens"] for r in records),
                "mean_eos_rate": mean(r["eos_present"] for r in records),
            }
            sample_rows.append(
                [
                    label,
                    str(k),
                    f"{record['geometric_mean_ppl']:.1f}",
                    f"{100 * record['mean_repeat4']:.2f}",
                    f"{record['mean_content_tokens']:.1f}",
                    f"{100 * record['mean_eos_rate']:.1f}",
                ]
            )
    contrast = [r for r in compute["prediction_contrasts"] if r["panel"] == "fresh"]
    assert len(contrast) == 1 and contrast[0]["a"] == "fastv2" and contrast[0]["b"] == "fixed"
    deltas = [compute_pred["fastv2", s]["content_bpb"] - compute_pred["fixed", s]["content_bpb"] for s in (48, 49)]
    assert all(abs(a - b) < 1e-12 for a, b in zip(deltas, contrast[0]["delta_a_minus_b_by_training_seed"], strict=True))
    table(
        "fastv2-compute",
        "Fast-v2 at approximately matched conversion compute.",
        ["Recipe", "Seed", "Conversion TPP", "Updates", r"FLOPs/$10^{16}$", "Train min.", "Block-end BPB"],
        cost_rows,
        "Each pair shares a 10 TPP AR parent. Fast-v2 uses 0.83--0.84\\% more estimated conversion FLOPs. Timings mix A100 and A800 GPUs. "
        r"Fast-v2 pads every input to the block boundary, so there is no distinct one-mask result.",
        "lrrrrrr",
    )
    table(
        "fastv2-compute-generation",
        "Generation after the compute-budget comparison.",
        ["Arm", "K", "Reference PPL", "Repeat4 \\%", "Length", "EOS \\%"],
        sample_rows,
        "Independent commitment at BL32, temperature 1, top-p 0.9 and cap 256. Each endpoint uses 32 prompts and two proposal seeds on the now-opened main panel. PPL is the geometric mean of seed-level pooled PPLs under the frozen internal 20M AR20 scorer; other columns are arithmetic seed means. EOS is observed occurrence, not accuracy against a gold stopping point. K1's lower PPL accompanies longer output and fewer EOS emissions; K4 shows no consistent likelihood gain. This is not a general generation-quality ranking.",
        "lrrrrr",
    )
    return outputs

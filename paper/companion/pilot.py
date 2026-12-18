"""Two-seed pilot. Keep response-weighted and token-weighted perplexity separate."""

import math
from functools import partial
from statistics import mean, median

from .formatting import bpb, bpb_delta, bpb_interval, marked_delta
from .tables import add_table


def analyze(data):
    out = {}
    for size, key in (("20m", "samples"), ("135m", "larger")):
        raw = data[size]
        if len(raw["bytes"]) != 256 or sum(raw["bytes"]) != 38504:
            raise ValueError("Unexpected pilot panel")
        cells = {k: sum(bits) / sum(raw["bytes"]) for k, bits in raw["bits"].items()}
        for layout in ("legacy", "block_end"):
            diff = mean(cells[f"bd3_optimized_s{s}_{layout}"] - cells[f"bd3_fixed_s{s}_{layout}"] for s in (48, 49))
            if not math.isclose(diff, raw["terms"][layout]["total"]["bpb"], abs_tol=1e-5):
                raise ValueError("Pilot losses disagree with the stopping decomposition")
        samples = {}
        for name in ("fixed", "optimized"):
            for layout in ("legacy", "block_end"):
                rows = [r for r in data[key] if r["model"].split("_")[1] == name and r["layout"] == layout]
                lengths = [int(r["generated_content_tokens"]) for r in rows]
                if len(lengths) != 128 or not all(0 <= n <= 256 for n in lengths):
                    raise ValueError("Invalid generation lengths")
                cell = f"{name}/{layout}"
                result = samples[cell] = dict(
                    eos=sum(n < 256 for n in lengths),
                    empty=lengths.count(0),
                    median=median(lengths),
                    final_slot=sum(n % 32 == 31 for n in lengths),
                )
                if size == "20m":
                    counts = [int(r["scored_tokens"]) for r in rows]
                    losses = [float(r["nll_sum"]) for r in rows]
                    if any(s < 0 or n < 0 or (n == 0 and s != 0) for n, s in zip(counts, losses, strict=True)):
                        raise ValueError("Invalid reference score")
                    result.update(
                        data["aggregates"][cell],
                        token_ppl=math.exp(math.fsum(losses) / sum(counts)),
                        response_ppl=math.exp(mean(s / n for n, s in zip(counts, losses, strict=True) if n)),
                    )
        out[size] = dict(cells=cells, samples=samples, terms=raw["terms"])
    return out


def render(pilot):
    outputs = {}
    table = partial(add_table, outputs, "components")
    rows = []
    for size in ("20m", "135m"):
        contrasts = pilot[size]["terms"]
        for key, layout in (
            ("legacy", "One mask"),
            ("block_end", "To block end"),
            ("interaction", "Change across layouts"),
        ):
            total, cont, token = (contrasts[key][term] for term in ("total", "continue", "lexical"))
            assert math.isclose(total["bpb"], cont["bpb"] + token["bpb"], abs_tol=1e-6)
            estimate = marked_delta(token["bpb"], token["lo"], token["hi"])
            rows.append(
                [
                    size.upper(),
                    layout,
                    bpb_delta(total["bpb"]),
                    bpb_delta(cont["bpb"]),
                    f"${estimate}$",
                    bpb_interval(token["lo"], token["hi"]),
                ]
            )
    table(
        "eos-decomposition",
        "Stopping and token prediction in the two-seed pilot.",
        ["Size", "Layout", "Total", "Continue", "Token given continuation", r"95\% interval (token)"],
        rows,
        "Entries give calibrated minus fixed loss in BPB. Negative values favor calibration. The change across layouts is the block-end difference minus the one-mask difference. Intervals apply only to conditional token loss, averaged over seeds. Bold estimates have paired 95\\% document-bootstrap intervals excluding zero.",
        "llrrrr",
    )

    free_rows = []
    for layout, label in (("legacy", "One mask"), ("block_end", "To block end")):
        for arm, noise in (("fixed", "Fixed"), ("optimized", "Calibrated")):
            r = pilot["20m"]["samples"][f"{arm}/{layout}"]
            free_rows.append(
                [
                    label,
                    noise,
                    f"{r['token_ppl']:.1f}",
                    f"{r['response_ppl']:.1f}",
                    bpb(r["gemma_bpb"]),
                    f"{r['median']:.0f}",
                    str(r["eos"]),
                    str(r["empty"]),
                    f"{100 * r['repeated4']:.1f}",
                ]
            )
    table(
        "free-mask-layout",
        "Free generation from the four 20M pilot checkpoints.",
        [
            "Masks",
            "Range",
            r"\shortstack{PPL\\Each token\\counts equally}",
            r"\shortstack{PPL\\Each response\\counts equally}",
            "Ref. BPB",
            r"\shortstack{Median\\tokens}",
            "EOS",
            "Empty",
            r"\shortstack{Repeat-4\\(\%)}",
        ],
        free_rows,
        "Each row covers 128 continuations. Both perplexities exponentiate mean Gemma log loss on nonempty text. The first pools all scored tokens. The second averages within each response, then across responses. Reference BPB pools by byte. Length counts content tokens before EOS or 256 if the cap was reached without EOS. Repeat-4 averages over outputs with at least four content tokens.",
        "llrrrrrrr",
    )
    return outputs

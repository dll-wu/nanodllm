"""Causal parent references and the length-matched document-ending diagnostic."""

import math
from statistics import mean

SEEDS = {"20M": ("d4", range(101, 117)), "135M": ("d12", (201, 221, 241, 261))}
MEASURES = ("p_eos_end", "p_eos_continuing", "auroc", "expected_tpr_top_p", "expected_fpr_top_p")
LAYOUTS = ("one_mask", "block_end")
ARMS = ("fixed", "calibrated")


def parent_scores(parents):
    if len(parents) != 12:
        raise ValueError("Expected two AR parents per allocation comparison.")
    scores = {}
    for key, run in parents.items():
        if run["bytes"] != 38504 or not 0 < run["nats"] < math.inf:
            raise ValueError(f"Invalid parent total for {key}")
        scores[key] = run["nats"] / math.log(2) / run["bytes"]
    return scores


def stopping_rates(stopping):
    """Average the 16+16 examples at each of two lengths per slot, then weight seeds equally."""
    expected = {f"{depth}-s{seed}-{arm}" for depth, seeds in SEEDS.values() for seed in seeds for arm in ARMS}
    if set(stopping) != expected:
        raise ValueError("Incomplete paired seed roster")
    for name, run in stopping.items():
        for layout in LAYOUTS:
            slots = run[layout]
            if len(slots) != 32 or any(not 0 <= slot[k] <= 1 for slot in slots for k in MEASURES):
                raise ValueError(f"Invalid probability or slot count for {name}")
        if run["one_mask"][-1] != run["block_end"][-1]:
            raise ValueError(f"Layouts differ with exactly one slot left for {name}")

    rates = {}
    for size, (depth, seeds) in SEEDS.items():
        rates[size] = {}
        for arm in ARMS:
            runs = [stopping[f"{depth}-s{seed}-{arm}"] for seed in seeds]
            row = {}
            for layout in LAYOUTS:
                slots = [{k: mean(r[layout][i][k] for r in runs) for k in MEASURES} for i in range(32)]
                row[layout] = {
                    "interior": {k: mean(s[k] for s in slots[:-1]) for k in MEASURES},
                    "final": slots[-1],
                    "slots": slots,
                }
            rates[size][arm] = row
    return rates


def percent(value):
    return r"$<0.01$" if 0 < value < 0.0001 else f"{100 * value:.2f}"


def boundary_rows(rates):
    lines = []
    for size in SEEDS:
        for arm in ARMS:
            if lines:
                lines.append(r"\midrule" if arm == "fixed" else r"\addlinespace[3pt]")
            for i, (layout, region, label) in enumerate(
                (
                    ("one_mask", "interior", "One mask"),
                    ("block_end", "interior", "To block end"),
                    ("one_mask", "final", "Both"),
                )
            ):
                values = rates[size][arm][layout][region]
                cells = [size if i == 0 else "", arm.capitalize() if i == 0 else "", "32" if i == 2 else "1--31", label]
                cells.extend(f"{values[k]:.3f}" if k == "auroc" else percent(values[k]) for k in MEASURES)
                lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def render(rates, templates):
    figure = templates["figures/eos-position.tex"]
    table = templates["tables/eos-boundaries.tex"]
    for size in SEEDS:
        for layout in LAYOUTS:
            slots = rates[size]["calibrated"][layout]["slots"]
            points = " ".join(f"({i},{100 * s['expected_tpr_top_p']:.5f})" for i, s in enumerate(slots, 1))
            figure = figure.replace(f"@{size}-{layout}@", points)
    return {
        "figures/eos-position.tex": figure,
        "tables/eos-boundaries.tex": table.replace("@rows@", boundary_rows(rates)),
    }

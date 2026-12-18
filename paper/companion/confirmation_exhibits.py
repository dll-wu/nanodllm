"""Generate Figure 1 and the confirmation appendix from the portable paired estimates."""

from .formatting import bpb_delta, bpb_interval

NAMES = {
    "bd3": "Calibration",
    "mixed": "Mixed lengths",
    "irregular": "Irregular lengths",
    "schedule": "Curriculum",
}
ARMS = {
    "fixed": "Fixed range",
    "calibrated": "Calibrated range",
    "fixed_bl32": "Fixed length",
    "mixed_bl": "Mixed lengths",
    "irregular_bl": "Irregular lengths",
    "schedule_fixed": "Fixed schedule",
    "curriculum": "Curriculum",
}


def interval(values):
    estimate, low, high = values
    return rf"$ {bpb_delta(estimate)}\,{bpb_interval(low, high)} $"


def confirmation_exhibits(values):
    plot, effects, breakdown, samples = [], [], [], []
    for depth, size in (("d4", "20M"), ("d12", "135M")):
        study = values[depth]
        assert len(study["seeds"]) == (16 if depth == "d4" else 4)
        for method, item in study["contrasts"].items():
            title = NAMES[method]
            y = -len(effects) * 0.81 - (0.68 if depth == "d12" else 0)
            plot.append(rf"\contrastname{{{y:.2f}}}{{{title}}}")
            for name, offset, symbol in (("legacy", 0.16, "singlemark"), ("block_end", -0.16, "blockmark")):
                center, low, high = item["total"][name]
                assert -0.15 < low < center < high < 0.28
                plot.append(
                    rf"\{symbol}{{{y + offset:.2f}}}{{{center:.7f}}}{{{low:.7f}}}{{{high:.7f}}}{{{bpb_delta(center)}}}"
                )
            p = item.get("holm", item["p"])
            p_text = r"$<0.001$" if p < 0.001 else f"$ {p:.3f} $"
            effects.append(
                [
                    size,
                    title,
                    *[interval(item["total"][k]) for k in ("legacy", "block_end", "interaction")],
                    p_text,
                ]
            )
            share = "---"
            if "stop_share" in item:
                avg, low, high = item["stop_share"]
                share = rf"{avg * 100:.1f} [{low * 100:.1f}, {high * 100:.1f}]"
            breakdown.append(
                [
                    size,
                    title,
                    interval(item["stop"]["interaction"]),
                    interval(item["conditional"]["interaction"]),
                    share,
                ]
            )
        for name in (k for k in ARMS if k in study["samples"]):
            one, block = (study["samples"][name][layout] for layout in ("legacy", "block_end"))
            n = one["outputs"]
            assert n == block["outputs"] == 256 * len(study["seeds"])
            assert all(r["eos"] + r["capped"] == n for r in (one, block))
            if name in ("fixed_bl32", "schedule_fixed") or (depth == "d12" and name == "fixed"):
                size_mark = r"\addlinespace[2pt]" + size
            else:
                size_mark = size
            samples.append(
                [
                    size_mark,
                    ARMS[name],
                    *[f"{r['median']:g}" for r in (one, block)],
                    *[f"{100 * r['empty'] / n:.1f}" for r in (one, block)],
                    *[f"{100 * r['capped'] / n:.1f}" for r in (one, block)],
                    f"{block['final_slot']:,}/{block['eos']:,}",
                ]
            )
    assert len(effects) == 5 and len(samples) == 9

    def rows(data):
        body = "\n".join(" & ".join(row) + r" \\" for row in data)
        return "\\def\\confirmationrows{%\n" + body + "%\n}"

    return {
        "figures/confirmation-marks.tex": "\n".join(plot),
        "tables/confirmation-effects.tex": rows(effects),
        "tables/confirmation-breakdown.tex": rows(breakdown),
        "tables/confirmation-generation.tex": rows(samples),
    }

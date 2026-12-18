"""Replay the mask-layout confirmation and its secondary EOS decomposition offline."""

from __future__ import annotations

from itertools import product

import numpy as np

SEEDS = {"d4": list(range(101, 117)), "d12": [201, 221, 241, 261]}
PAIRS = {
    "bd3": ("calibrated", "fixed"),
    "mixed": ("mixed_bl", "fixed_bl32"),
    "irregular": ("irregular_bl", "fixed_bl32"),
    "schedule": ("curriculum", "schedule_fixed"),
}
ARMS = {"d4": tuple(dict.fromkeys(name for pair in PAIRS.values() for name in pair)), "d12": PAIRS["bd3"]}
LAYOUTS = ("legacy", "block_end")
TERMS = ("total", "stop", "conditional")


def resample(losses, sizes, strata):
    """Match the locked 100-draw RNG batches. All four columns share both sets of draws."""
    rng = np.random.default_rng(20261214)
    groups = [np.flatnonzero(strata == s) for s in ("short", "long")]
    if [len(g) for g in groups] != [512, 512]:
        raise ValueError("Expected 512 short and 512 long documents")
    values = []
    for _ in range(100):
        seeds = rng.integers(len(losses), size=(100, len(losses)))
        docs = np.concatenate([rng.choice(g, (100, len(g))) for g in groups], axis=1)
        # Seed counts avoid materializing a batch of 100 copies of the entire panel.
        weights = np.eye(len(losses))[seeds].mean(axis=1)
        means = np.einsum("ir,rdm->idm", weights, losses)
        summed = means[np.arange(100)[:, None], docs].sum(axis=1)
        values.append(summed / sizes[docs].sum(axis=1)[:, None])
    return np.concatenate(values)


def decompose(losses):
    total, stop = losses[:, :2], losses[:, 2:]
    parts = np.stack([total, stop, total - stop], axis=1)
    return np.concatenate([parts, parts[:, :, 1:] - parts[:, :, :1]], axis=-1)


def estimate(values, replicates):
    return [float(values.mean()), *np.quantile(replicates, [0.025, 0.975]).tolist()]


def contrast(losses, sizes, strata):
    """Index terms by total, EOS penalty, conditional. The layout shift is block end minus single."""
    sample = decompose(losses.sum(axis=1) / sizes.sum())
    draws = decompose(resample(losses, sizes, strata))
    shifts = sample[:, 0, 2]
    signs = np.array(list(product((-1, 1), repeat=len(shifts))), dtype=np.int8)
    p = float((np.abs((signs * shifts).sum(axis=1)) >= abs(shifts.sum())).mean())
    names = (*LAYOUTS, "interaction")
    result = dict(
        p=p,
        block_end_nonnegative=int(np.count_nonzero(draws[:, 0, 1] >= 0)),
        bootstrap_draws=len(draws),
        per_seed={key: sample[:, 0, j].tolist() for j, key in enumerate(names)},
        reversed=int(np.sum(sample[:, 0, 0] * sample[:, 0, 1] < 0)),
        conditional_wins=[int((sample[:, 2, j] < 0).sum()) for j in (0, 1)],
    )
    for i, term in enumerate(TERMS):
        result[term] = {key: estimate(sample[:, i, j], draws[:, i, j]) for j, key in enumerate(names)}
    # A ratio becomes unstable if the total interaction can plausibly be zero.
    _, lo, hi = result["total"]["interaction"]
    if lo * hi > 0:
        ratio = draws[:, 1, 2] / draws[:, 0, 2]
        result["stop_share"] = [
            float(sample[:, 1, 2].mean() / shifts.mean()),
            *np.quantile(ratio, [0.025, 0.975]).tolist(),
        ]
    return result


def generation(records):
    lengths = np.asarray([r["lengths"] for r in records])
    if (
        lengths.shape != (len(records), 2, 256)
        or not np.issubdtype(lengths.dtype, np.integer)
        or np.any((lengths < 0) | (lengths > 256))
    ):
        raise ValueError("Expected 256 bounded output lengths per seed and layout")
    result = {}
    for j, layout in enumerate(LAYOUTS):
        n = lengths[:, j].ravel()
        result[layout] = dict(
            outputs=len(n),
            median=float(np.median(n)),
            empty=int(sum(n == 0)),
            capped=int(sum(n == 256)),
            eos=int(sum(n < 256)),
            final_slot=int(sum(n % 32 == 31)),
        )
    return result


def analyze(data):
    sizes = np.array([d[1] for d in data["documents"]]) * np.log(2)
    strata = np.array([d[0] for d in data["documents"]])
    if (
        len(data["documents"]) != 1024
        or np.any(sizes <= 0)
        or sum(d[1] for d in data["documents"]) != 153098
        or sum(d[2] for d in data["documents"]) != 32757
    ):
        raise ValueError("Invalid confirmation panel")
    result = dict(panel=data["panel"])
    for depth, seeds in SEEDS.items():
        records = {arm: [data["models"][f"{depth}-{seed}-{arm}"] for seed in seeds] for arm in ARMS[depth]}
        losses = {arm: np.array([r["nats"] for r in items]) for arm, items in records.items()}
        for values in losses.values():
            if values.shape != (len(seeds), 1024, 4) or not np.isfinite(values).all():
                raise ValueError(f"Invalid paired loss matrix for {depth}")
        contrasts = {k: contrast(losses[a] - losses[b], sizes, strata) for k, (a, b) in PAIRS.items() if a in records}
        if depth == "d4":
            bound = 0.0
            for i, row in enumerate(sorted(contrasts.values(), key=lambda r: r["p"])):
                bound = max(bound, row["p"] * (len(contrasts) - i))
                row["holm"] = min(bound, 1.0)
        result[depth] = dict(
            seeds=seeds,
            contrasts=contrasts,
            target_increase=float(
                np.mean(
                    [
                        a["active"] / b["active"] - 1
                        for a, b in zip(records["calibrated"], records["fixed"], strict=True)
                    ]
                )
            ),
            samples={k: generation(v) for k, v in records.items()},
        )
    return result


# Distinct controls matter even when their block lengths are identical.
SCREEN = {
    "fast_original": ("fastv2", "block_fixed", [48, 49]),
    "fast_revised": ("fastv2", "revised_fixed", [48, 49]),
    "matched_compute": ("short_fastv2", "revised_fixed", [48, 49]),
    "llada1": ("llada1", "mdlm", [48, 49]),
    "adaptive": ("A1", "A0", [117, 118, 119]),
    "wedlm": ("W1", "W0", [117, 118, 119]),
    "efficient": ("M1", "M0", [117, 118, 119]),
}


def common_panel(data):
    """Table 1 excludes the mask logit for every arm. Figure 1 retains each pair's native vocabulary."""
    sizes = np.array([d[1] for d in data["documents"]]) * np.log(2)
    strata = np.array([d[0] for d in data["documents"]])
    pairs = {key: (*arms, SEEDS["d4"]) for key, arms in PAIRS.items()} | SCREEN
    expected = {f"{arm}-s{s}" for a, b, seeds in pairs.values() for arm in (a, b) for s in seeds}
    losses = {name: np.asarray(row) for name, row in data["block_end"].items()}
    if expected != losses.keys() or any(v.shape != sizes.shape or not np.isfinite(v).all() for v in losses.values()):
        raise ValueError("Incomplete block-end panel")
    scores = {k: float(v.sum() / sizes.sum()) for k, v in losses.items()}

    def paired(a, b, seeds, joint):
        differences = np.stack([losses[f"{a}-s{s}"] - losses[f"{b}-s{s}"] for s in seeds])
        by_seed = differences.sum(axis=1) / sizes.sum()
        sample = differences if joint else differences.mean(axis=0, keepdims=True)
        draws = resample(sample[:, :, None], sizes, strata)[:, 0]
        return dict(
            delta_by_seed=by_seed.tolist(),
            mean_delta_bpb=float(by_seed.mean()),
            interval_95=np.quantile(draws, [0.025, 0.975]).tolist(),
            p_improve=float((draws >= 0).mean()),
            improved=int((by_seed < 0).sum()),
        )

    contrasts = {}
    for key, (candidate, control, seeds) in pairs.items():
        joint = key in PAIRS
        contrasts[key] = dict(
            candidate=candidate,
            control=control,
            seeds=seeds,
            draws=10000,
            resampled="seeds_and_documents" if joint else "documents_only",
            no_mask={"block_end": paired(candidate, control, seeds, joint)},
        )
    reductions = {
        "control_change": paired("block_fixed", "revised_fixed", [48, 49], False),
        "shorter_and_no_crop": paired("short_fastv2", "fastv2", [48, 49], False),
    }
    return dict(
        panel=data["panel"],
        documents=len(sizes),
        content_bytes=sum(d[1] for d in data["documents"]),
        content_positions=sum(d[2] for d in data["documents"]),
        block_end_bpb=scores,
        contrasts=contrasts,
        reductions=reductions,
    )

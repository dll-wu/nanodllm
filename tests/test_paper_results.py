import hashlib
import json
import math
import os
import shutil
import subprocess
import sys

import pytest
from paper.companion.__main__ import verify
from paper.companion.formatting import bpb, bpb_delta, bpb_interval, one
from paper.companion.reproduce import ROOT, load


@pytest.fixture(scope="module")
def rebuilt():
    return verify()


def test_exact_exhibit_inventory(rebuilt):
    outputs, _ = rebuilt
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    paper = manifest["paper_exhibits"]
    assert sorted(v["number"] for k, v in paper.items() if k.startswith("tables/")) == list(range(1, 23))
    assert sorted(v["number"] for k, v in paper.items() if k.startswith("figures/")) == list(range(1, 11))
    assert len(outputs) == 85
    input_names = {name.split(".")[0] for name in manifest["inputs"]}
    for name, entry in paper.items():
        assert name in outputs
        assert set(entry["evidence"]) <= input_names
    for name, record in manifest["outputs"].items():
        assert hashlib.sha256(outputs[name].encode()).hexdigest() == record["sha256"]
        assert set(record["inputs"]) <= input_names


def test_display_policy_and_decoder_example(rebuilt):
    outputs, stats = rebuilt
    assert bpb(None) == "---"
    assert bpb_delta(-0.00078) == "-0.0008"
    assert bpb_delta(0.001) == "+0.001"
    assert bpb_interval(-0.0236, 0.0005) == "[-0.0236, +0.0005]"
    marks = outputs["figures/evaluation-marks.tex"]
    assert r"\reuserepeatrange{22.4--26.0\%}" in marks
    assert r"\freshrepeatrange{0.02--0.04\%}" in marks
    assert r"\freshsampleppl{214.1}" in marks
    assert all(word not in marks for word in ("opening", "promptending"))
    assert stats["decoder_example_ppl"]["reuse"] == pytest.approx(8.4, abs=0.05)


def test_component_document_resampling(rebuilt):
    _, stats = rebuilt
    contrasts = stats["historical_component_contrasts"]
    assert contrasts["bd3_optimized"]["mean_delta"] == pytest.approx(-0.052152949866247855, abs=1e-12)
    assert contrasts["bd3_optimized"]["paired_document_bootstrap_95"] == pytest.approx(
        [-0.06747791433115304, -0.037846529522050004], abs=1e-12
    )
    assert contrasts["full_budget"]["paired_document_bootstrap_95"][1] < 0
    assert contrasts["matched_compute"]["paired_document_bootstrap_95"][1] > 0
    assert contrasts["shorter_conversion"]["paired_document_bootstrap_95"][0] < 0
    assert contrasts["control_change"]["mean_delta"] + contrasts["shorter_conversion"]["mean_delta"] == pytest.approx(
        contrasts["matched_compute"]["mean_delta"] - contrasts["fastv2"]["mean_delta"], abs=1e-12
    )


def test_transfer_scopes_and_weights(rebuilt):
    outputs, stats = rebuilt
    assert len(stats["transfer"]["full_sequence"]) == 6
    assert all(row["delta_bpb"] < 0 for row in stats["transfer"]["full_sequence"])
    d8 = one(stats["transfer"]["block"], panel="holdout", depth=8, metric="common/block_end")
    assert d8["seeds"] == [50, 51, 52]
    assert d8["delta_bpb"] == pytest.approx(-0.0392061882, abs=1e-9)
    assert "confidence_interval_bpb" not in d8
    assert r"\allocationcurve" in outputs["figures/transfer-marks.tex"]
    d12 = stats["block_holdout"]["runs"]["d12"]["comparisons"]["conversion"]
    assert d12["common/block_end"]["delta_bpb"] < 0 < d12["common/legacy"]["delta_bpb"]
    sig = stats["diagnostics"]
    assert sig["fp32_cache_comparisons"] == 324
    assert sig["fp32_max_logit_error"] == 5.7220458984375e-5
    assert sig["fp32_max_logit_error"] <= 5.73e-5
    assert sig["trainer_replay_mean_bpb"]["matched_nanodllm"] == pytest.approx(1.899184, abs=5e-7)


def test_primary_tasks_and_shared_item_intervals(rebuilt):
    _, stats = rebuilt
    panels = load("block")["task_panels"]
    assert len(panels) == 21 and sum(p["items"] for p in panels.values()) == 8845
    counts = load("task-counts")
    for depth, expected in [
        ("d12", [0.1531568569456766, 1.8389972622270756]),
        ("d20", [-0.5617059889730694, 1.0776791876170757]),
    ]:
        groups = counts[depth]
        assert len(groups) == 20
        (joint,) = [g for g in groups if len(g["tasks"]) > 1]
        assert set(joint["tasks"]) == {"hellaswag", "hellaswag_zeroshot"}
        a = stats["block_tasks"]["depths"][depth]["aggregates"]["mean_nelbo__block_full_mask"]
        assert a["non_improving_draws"] == {"d12": 103, "d20": 2653}[depth]
        assert a["conditional_raw_95ci_pp"] == pytest.approx(expected, abs=1e-12)
        assert a["conditional_centered_v2_95ci_pp"][0] < 0 < a["conditional_centered_v2_95ci_pp"][1]


def test_scoring_denominators(rebuilt):
    outputs, stats = rebuilt
    row = one(stats["large_model_generation"], depth=20, recipe="scratch40", panel="fresh", decoder="k4_bl32")
    assert row["gemma_ppl"] == math.exp(row["nll_sum"] / row["scored_tokens"])
    assert row["gemma_bpb"] == row["nll_sum"] / (row["scored_bytes"] * math.log(2))
    assert "3.55 & 95.3 & 1.502 & 0.83 & 3/64" in outputs["tables/final-model-rows.tex"]


def test_standalone_cli_and_input_drift(tmp_path):
    # Exercise the distribution boundary with only the companion on sys.path.
    package = tmp_path / "paper"
    package.mkdir()
    shutil.copy2(ROOT.parent / "__init__.py", package)
    companion = package / "companion"
    shutil.copytree(ROOT, companion, ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, "-B", "-m", "paper.companion"]
    output_dir = tmp_path / "out"
    subprocess.run([*cmd, "--output", str(output_dir)], cwd=tmp_path, env=env, check=True)
    assert len(list(output_dir.rglob("*.tex"))) == 85
    files = {p: p.read_bytes() for p in output_dir.rglob("*") if p.is_file()}
    subprocess.run([*cmd, "--output", str(output_dir)], cwd=tmp_path, env=env, check=True)
    assert all(p.read_bytes() == expected for p, expected in files.items())
    (companion / "data/component-losses.json").write_text("{}")
    failed = subprocess.run([*cmd, "--check"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert failed.returncode != 0 and "pinned public snapshots" in failed.stderr


def test_shared_block_end_replay(rebuilt):
    outputs, stats = rebuilt
    panel = stats["common_panel"]
    assert panel["panel"] == stats["confirmation"]["panel"]
    assert (panel["documents"], panel["content_bytes"], panel["content_positions"]) == (1024, 153098, 32757)
    assert len(panel["block_end_bpb"]) == 142
    assert len(panel["contrasts"]) == 11
    for key, row in panel["contrasts"].items():
        col = row["no_mask"]["block_end"]
        assert row["resampled"] == ("seeds_and_documents" if len(row["seeds"]) == 16 else "documents_only")
        assert col["improved"] == sum(v < 0 for v in col["delta_by_seed"])
        assert len(col["delta_by_seed"]) == len(row["seeds"])
        if key == "matched_compute":
            assert col["mean_delta_bpb"] == pytest.approx(-0.01160321, abs=5e-9)
            assert col["p_improve"] == 0
    assert outputs["tables/component-budget-rows.tex"].count(r"\componentmark{") == 11


def test_mask_layout_interactions_and_stops(rebuilt):
    _, stats = rebuilt
    study = stats["confirmation"]
    small = study["d4"]["contrasts"]["bd3"]
    assert len(study["d4"]["seeds"]) == 16 and len(study["d12"]["seeds"]) == 4
    assert small["reversed"] == 15
    assert small["total"]["legacy"][0] > 0 > small["total"]["block_end"][0]
    assert small["total"]["interaction"][0] == pytest.approx(
        small["stop"]["interaction"][0] + small["conditional"]["interaction"][0]
    )
    assert small["holm"] == pytest.approx(4 * 2 / 2**16)
    assert small["stop_share"][0] == pytest.approx(0.91628, abs=1e-5)
    assert study["d12"]["contrasts"]["bd3"]["p"] == 0.5
    samples = study["d12"]["samples"]["fixed"]
    assert samples["legacy"]["empty"] == 569
    assert samples["block_end"]["capped"] == 992
    assert samples["block_end"]["eos"] == 32
    pilot = stats["pilot"]["20m"]["samples"]["fixed/legacy"]
    assert pilot["token_ppl"] == pytest.approx(137.78, abs=0.01)
    assert pilot["response_ppl"] == pytest.approx(744.95, abs=0.01)


def test_allocation_pairs(rebuilt):
    outputs, stats = rebuilt
    comparisons = stats["block_allocation"]
    assert [v["depth"] for v in comparisons] == [4, 8, 8, 8, 8, 12, 20]
    assert comparisons[-1]["metrics"]["common/block_end"]["delta_bpb"] == pytest.approx(0.00628176, abs=1e-8)
    assert (
        r"477M & 0.853 & 0.841 & 1.113 & 1.175 & \textbf{1.090} & 0.877 & \textbf{0.863} & 0.869"
        in outputs["tables/allocation-rows.tex"]
    )


def test_causal_references(rebuilt):
    _, stats = rebuilt
    parents = stats["ar_parents"]
    assert len(parents) == 12
    assert parents["d20-s50-ar10"] == pytest.approx(0.8534928053769366)
    for row in stats["block_allocation"]:
        if row["depth"] == 8 and row["conversion_lr"] != 0.00175:
            continue
        for budget, field in [(10, "reference_bpb"), (20, "candidate_bpb")]:
            parent = parents[f"d{row['depth']}-s{row['seed']}-ar{budget}"]
            for layout in ("common/legacy", "common/block_end"):
                assert row["metrics"][layout][field] > parent


def test_length_matched_eos(rebuilt):
    outputs, stats = rebuilt
    rates = stats["stopping"]
    for size in ("20M", "135M"):
        for arm in ("fixed", "calibrated"):
            row = rates[size][arm]
            assert row["block_end"]["final"] == row["one_mask"]["final"]
    large = rates["135M"]["calibrated"]
    assert large["block_end"]["interior"]["auroc"] == pytest.approx(0.96860824)
    assert large["block_end"]["interior"]["expected_tpr_top_p"] == pytest.approx(0.034172076)
    assert large["one_mask"]["interior"]["expected_fpr_top_p"] == pytest.approx(0.5606, abs=0.00005)
    assert rates["20M"]["fixed"]["block_end"]["interior"]["auroc"] == pytest.approx(0.924, abs=0.0005)
    assert "56.55 & 1.18" in outputs["tables/eos-boundaries.tex"]
    plot = outputs["figures/eos-position.tex"]
    assert "@" not in plot
    assert plot.count("(32,56.55002)") == 2

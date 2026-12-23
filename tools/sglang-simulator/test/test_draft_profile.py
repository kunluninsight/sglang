from pathlib import Path
"""Unit tests for BIC-based speculative draft profile fitting."""

import json

import pytest
from sglang_simulator.simulation.draft import CorrectDraftsDistribution
from sglang_simulator.tools.train_ml_time_predictor.draft_profile import (
    extract_committed_sequences,
    fit_draft_profile,
    fit_draft_profile_from_root,
)


def test_fit_selects_pooled_for_stationary_sequences():
    sequences = [[4] * 30 for _ in range(80)]
    fit = fit_draft_profile(sequences, width=4)
    assert fit.kind == "pooled"
    assert isinstance(fit.config, list)
    assert fit.config == [0, 0, 0, 2400]
    assert CorrectDraftsDistribution(fit.config).max_correct_drafts == 3


def test_fit_selects_two_phase_for_constant_early_regime():
    # First 4 steps all commit 1, steps 5..30 all commit 4.
    sequences = [[1, 1, 1, 1] + [4] * 26 for _ in range(80)]
    fit = fit_draft_profile(sequences, width=4)
    assert fit.kind == "two_phase"
    assert fit.config["initial_steps"] == 4
    assert fit.config["initial_histogram"] == [320, 0, 0, 0]
    assert fit.config["histogram"] == [0, 0, 0, 2080]
    assert fit.bic < fit.pooled_bic


def test_fit_selects_per_step_for_distinct_ramp_up():
    # Steps 1..4 ramp distinctly from 1 -> 2 -> 3 -> 4, then steady 4.
    sequences = [[1, 2, 3, 4] + [4] * 26 for _ in range(80)]
    fit = fit_draft_profile(sequences, width=4)
    assert fit.kind == "per_step"
    assert fit.config["initial_histograms"] == [
        [80, 0, 0, 0],
        [0, 80, 0, 0],
        [0, 0, 80, 0],
    ]
    assert fit.config["histogram"] == [0, 0, 0, 2160]
    dist = CorrectDraftsDistribution(fit.config, seed=0)
    from types import SimpleNamespace

    req = SimpleNamespace()
    assert [dist.sample(3, req) for _ in range(5)] == [0, 1, 2, 3, 3]


def test_fit_falls_back_to_pooled_when_samples_below_threshold():
    sequences = [[1, 2, 3] + [4] * 10 for _ in range(10)]
    fit = fit_draft_profile(sequences, width=4, min_step_samples=30)
    assert fit.kind == "pooled"


def test_extract_committed_sequences_deduplicates_by_verify_ct_across_files(tmp_path):
    rows_a = [
        {
            "forward_mode": 5,
            "step_id": 10,
            "verify_width": 4,
            "request_infos": [{"rid": "r1"}],
            "committed": [2],
            "verify_ct": [1],
        },
        {
            "forward_mode": 5,
            "step_id": 11,
            "verify_width": 4,
            "request_infos": [{"rid": "r1"}],
            "committed": [4],
            "verify_ct": [2],
        },
        # Prefill row must be ignored.
        {
            "forward_mode": 1,
            "step_id": 9,
            "request_infos": [{"rid": "r1"}],
            "committed": [1],
        },
    ]
    # Duplicate TP rank file with the same verify_ct must not double-count.
    for name in ("TP0-ADP0.schedule_batch.jsonl", "TP1.schedule_batch.jsonl"):
        (tmp_path / name).write_text(
            "\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8"
        )
    seqs, width = extract_committed_sequences(tmp_path.glob("*.schedule_batch.jsonl"))
    assert width == 4
    assert seqs == [[2, 4]]

    # Leader discovery + small-sample fit works end to end.
    fit = fit_draft_profile_from_root(tmp_path, min_step_samples=1)
    assert fit is not None and fit.width == 4 and fit.num_steps == 2


def test_train_records_draft_profile_when_available(tmp_path: Path):
    """trainer.main populates summary['draft_profile'] iff decode committed traces exist."""
    from sglang_simulator.tools.train_ml_time_predictor import train as trainer

    data_root = tmp_path / "run"
    data_root.mkdir()
    rows = []
    # 40 decode requests with clear ramp-up (step 1: 1, step 2+: 4)
    for req_i in range(40):
        rid = f"r{req_i}"
        base_t = 1.0 + req_i * 0.1
        for step_k, (comm, past_len) in enumerate(((1, 128), (4, 129), (4, 133)), start=1):
            rows.append(
                {
                    "forward_mode": 2,
                    "iter_latency": 0.005 + 0.0001 * step_k,
                    "start_timestamp": base_t + step_k * 0.01,
                    "end_timestamp": base_t + step_k * 0.01 + 0.005,
                    "request_infos": [
                        {
                            "rid": rid,
                            "extend_input_len": 4,
                            "prefix_indices_len": past_len + req_i,
                        }
                    ],
                    "committed": [comm],
                    "verify_ct": [step_k],
                    "accept_lens": [comm],
                }
            )
    (data_root / "TP0.schedule_batch.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    out_dir = tmp_path / "model_out"
    trainer.main(
        [
            "--data-root",
            str(data_root),
            "--forward-modes",
            "2",
            "--loss",
            "l2",
            "--out-dir",
            str(out_dir),
        ]
    )
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "draft_profile" in saved
    prof = saved["draft_profile"]
    assert prof["width"] == 4
    assert prof["num_requests"] == 40
    assert prof["num_steps"] == 120
    assert prof["kind"] in ("two_phase", "per_step")
    assert prof["bic"] < prof["pooled_bic"]

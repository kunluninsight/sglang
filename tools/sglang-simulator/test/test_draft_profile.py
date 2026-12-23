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


def test_single_file_root_multi_run_rids_and_missing_step_one(tmp_path: Path):
    """Direct file roots work, distinct dirs don't collide on RID, and verify_ct>1 never shifts to step 0."""
    from sglang_simulator.tools.train_ml_time_predictor.draft_profile import (
        extract_committed_step_maps,
    )

    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    run1.mkdir()
    run2.mkdir()

    def write_jsonl(path: Path, rows: list[dict]):
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # run1 and run2 both use rid="r1" with verify_ct=1 -> must count as 2 separate requests.
    f1 = run1 / "TP0-ADP0.schedule_batch.jsonl"
    f2 = run2 / "TP0-ADP0.schedule_batch.jsonl"
    write_jsonl(
        f1,
        [
            {"forward_mode": 2, "step_id": 1, "request_infos": [{"rid": "r1"}], "committed": [1], "verify_ct": [1], "verify_width": 4},
            {"forward_mode": 2, "step_id": 2, "request_infos": [{"rid": "r1"}], "committed": [4], "verify_ct": [2], "verify_width": 4},
            # Truncated request missing step 1 (starts at verify_ct=5) -> must map to index 4, NOT index 0.
            {"forward_mode": 2, "step_id": 3, "request_infos": [{"rid": "r_trunc"}], "committed": [4], "verify_ct": [5], "verify_width": 4},
        ],
    )
    write_jsonl(
        f2,
        [
            {"forward_mode": 2, "step_id": 1, "request_infos": [{"rid": "r1"}], "committed": [2], "verify_ct": [1], "verify_width": 4},
            {"forward_mode": 2, "step_id": 2, "request_infos": [{"rid": "r1"}], "committed": [4], "verify_ct": [2], "verify_width": 4},
        ],
    )
    # Direct file paths (not directories) must be discovered cleanly.
    fit = fit_draft_profile_from_root([f1, f2], min_step_samples=1)
    assert fit is not None
    assert fit.num_requests == 3
    assert fit.num_steps == 5
    assert len(fit.source_files) == 2

    maps, width = extract_committed_step_maps([f1, f2])
    assert width == 4
    # Verify truncated request sits at step index 4 and does not pollute step index 0.
    step0_vals = sorted(m[0] for m in maps if 0 in m)
    assert step0_vals == [1, 2]
    assert any(m == {4: 4} for m in maps)


def test_train_draft_profile_rids_file_prevents_fit_dev_mixing(tmp_path: Path):
    """--draft-profile-rids-file restricts draft profile fitting to the specified fit wave."""
    from sglang_simulator.tools.train_ml_time_predictor import train as trainer

    data_root = tmp_path / "run"
    data_root.mkdir()
    rows = []
    fit_rids = []
    for req_i in range(60):
        rid = f"fit-{req_i}" if req_i < 40 else f"dev-{req_i}"
        if req_i < 40:
            fit_rids.append(rid)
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
    trace_file = data_root / "TP0.schedule_batch.jsonl"
    trace_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rids_file = tmp_path / "fit_records.jsonl"
    rids_file.write_text(
        "\n".join(json.dumps({"rid": r}) for r in fit_rids) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "model_out"
    trainer.main(
        [
            "--data-root",
            str(trace_file),
            "--forward-modes",
            "2",
            "--loss",
            "l2",
            "--draft-profile-rids-file",
            str(rids_file),
            "--out-dir",
            str(out_dir),
        ]
    )
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    prof = saved["draft_profile"]
    assert prof["scope"] == "filtered_rids"
    assert prof["num_requests"] == 40
    assert prof["matched_rids"] == 40
    assert prof["num_steps"] == 120
    assert prof["source_files"] == [str(trace_file.resolve())]

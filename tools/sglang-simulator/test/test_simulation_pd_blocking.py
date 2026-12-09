"""Unit and live E2E tests for BLOCKING 1P1D PD disaggregation simulation."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from sglang_simulator.dataset.agentx import (
    AgentXSession,
    AgentXTurn,
    replay_agentx_1p1d_sessions,
)
from sglang_simulator.simulation.sglang import disaggregation

SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
ASSETS = SIMULATOR_ROOT / "test" / "assets"
EXAMPLES = SIMULATOR_ROOT / "examples"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_health(port: int, proc: subprocess.Popen, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Simulator server on port {port} exited early")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=1.0
            ) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Simulator server on port {port} did not become healthy")


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def test_blocking_bootstrap_server_room_lifecycle(monkeypatch):
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    port = _free_port()
    srv = disaggregation._SimulationBootstrapServer(host="127.0.0.1", port=port)
    try:
        assert disaggregation._query_room_status("127.0.0.1", port, 42) is None
        target_ts = time.time() + 0.05
        disaggregation._post_room_complete("127.0.0.1", port, 42, target_ts)
        got = disaggregation._query_room_status("127.0.0.1", port, 42)
        assert got == pytest.approx(target_ts, rel=0, abs=1e-4)
    finally:
        srv.shutdown()


def test_live_blocking_1p1d_pp2_prefill_and_decode_e2e(tmp_path):
    """Launch live PP=2 Prefill + TP=2 Decode HTTP simulators and run 2-turn 1P1D."""
    replay_table = tmp_path / "replay.json"
    replay_table.write_text(
        json.dumps(
            {
                json.dumps([[1, 128]]): 0.010,
                json.dumps([[128, 0]]): 0.080,
            }
        ),
        encoding="utf-8",
    )
    cfg = {
        "platform": {
            "accelerator": {
                "name": "stub_hw",
                "vendor": "stub",
                "hbm_capacity_gb": 80,
                "hbm_bandwidth_gb": 2000,
                "inter_node_bandwidth_gb": 400,
                "intra_node_bandwidth_gb": 600,
                "tflops": {},
            },
            "disk_read_bandwidth_gb": 8,
            "disk_write_bandwidth_gb": 8,
            "memory_read_bandwidth_gb": 64,
            "memory_write_bandwidth_gb": 64,
            "num_device_per_node": 8,
        },
        "predictor": {
            "name": "replay",
            "database_path": str(replay_table),
            "miss_strategy": "knn",
            "miss_knn_k": 1,
            "pp_comm_ms": 2.0,
        },
        "scheduler": {
            "data_type": "BF16",
            "kv_cache_data_type": "BF16",
            "backend_name": "sglang",
        },
        "kv_transfer_config": {
            "bandwidth_gbps": 1.0,
            "alpha_us": 50000.0,
            "bootstrap_alpha_s": 0.05,
        },
    }
    cfg_path = tmp_path / "pd_blocking_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    prefill_port = _free_port()
    prefill_nccl = _free_port()
    bootstrap_port = _free_port()
    decode_port = _free_port()
    decode_nccl = _free_port()

    base_env = os.environ.copy()
    base_env.update(
        CUDA_VISIBLE_DEVICES="",
        SGLANG_USE_CPU_ENGINE="1",
        SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="1",
        SGLANG_SIMULATOR_BACKEND="sglang",
        SGLANG_SIMULATOR_CONFIG_PATH=str(cfg_path),
        SGLANG_SIMULATOR_OUTPUT_MODE="BLOCKING",
        SGLANG_SIMULATOR_PD_LIVE_BLOCKING="1",
        OMP_NUM_THREADS="1",
    )

    prefill_cmd = [
        sys.executable,
        "-m",
        "sglang_simulator.simulation.sglang.launch_server",
        "--model-path",
        str(ASSETS / "qwen3-8b"),
        "--tokenizer-path",
        str(EXAMPLES / "assets" / "tokenizer"),
        "--device",
        "cpu",
        "--host",
        "127.0.0.1",
        "--port",
        str(prefill_port),
        "--nccl-port",
        str(prefill_nccl),
        "--disaggregation-mode",
        "prefill",
        "--disaggregation-transfer-backend",
        "mooncake",
        "--disaggregation-bootstrap-port",
        str(bootstrap_port),
        "--pp-size",
        "2",
        "--tp-size",
        "2",
        "--max-total-tokens",
        "8192",
        "--page-size",
        "64",
        "--chunked-prefill-size",
        "256",
        "--disable-overlap-schedule",
    ]
    decode_cmd = [
        sys.executable,
        "-m",
        "sglang_simulator.simulation.sglang.launch_server",
        "--model-path",
        str(ASSETS / "qwen3-8b"),
        "--tokenizer-path",
        str(EXAMPLES / "assets" / "tokenizer"),
        "--device",
        "cpu",
        "--host",
        "127.0.0.1",
        "--port",
        str(decode_port),
        "--nccl-port",
        str(decode_nccl),
        "--disaggregation-mode",
        "decode",
        "--disaggregation-transfer-backend",
        "mooncake",
        "--tp-size",
        "2",
        "--max-total-tokens",
        "8192",
        "--page-size",
        "64",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
    ]

    p_proc = d_proc = None
    try:
        p_proc = subprocess.Popen(prefill_cmd, env=base_env, preexec_fn=os.setsid)
        d_proc = subprocess.Popen(decode_cmd, env=base_env, preexec_fn=os.setsid)
        _wait_health(prefill_port, p_proc)
        _wait_health(decode_port, d_proc)

        prefix = [1000 + i for i in range(128)]
        sessions = [
            AgentXSession(
                session_id="pd_s0",
                turns=[
                    AgentXTurn(
                        turn_idx=0,
                        input_ids=prefix + [2000 + i for i in range(64)],
                        prompt_tokens=192,
                        output_tokens=4,
                    ),
                    AgentXTurn(
                        turn_idx=1,
                        input_ids=prefix + [3000 + i for i in range(64)],
                        prompt_tokens=192,
                        output_tokens=4,
                    ),
                ],
            )
        ]
        res = asyncio.run(
            replay_agentx_1p1d_sessions(
                f"http://127.0.0.1:{prefill_port}",
                f"http://127.0.0.1:{decode_port}",
                "127.0.0.1",
                bootstrap_port,
                sessions,
                concurrency=1,
                flush_cache_before=True,
                run_warmup_phase=False,
            )
        )
    finally:
        _stop_proc(d_proc)
        _stop_proc(p_proc)

    assert res["num_turns"] == 2
    assert res["total_output_tokens"] == 8
    # Turn 1 hits the 128-token prefix cached on the PP=2 Prefill server!
    assert res["turns"][0]["cached_tokens"] == 0
    assert res["turns"][1]["cached_tokens"] == 128
    # TTFT must include at least prefill compute (~80ms) + KV transfer alpha (~100ms).
    assert res["turns"][0]["ttft_ms"] >= 120.0
    assert res["mean_tpot_ms"] > 0.0


class _ConstModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, rows):
        return [self.value for _ in rows]


def test_config_manager_selects_role_specific_stage_database_paths(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import joblib
    from sglang_simulator.simulation.manager.config import ConfigManager
    from sglang_simulator.simulation.types import SchedulerConfig
    from sglang_simulator.spec import AcceleratorInfo, ModelInfo
    from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest
    from sglang_simulator.time_predictor.ml_features import ML_FEATURE_NAMES

    p0 = tmp_path / "p_pp0.pkl"
    p1 = tmp_path / "p_pp1.pkl"
    d0 = tmp_path / "d_tp8.pkl"
    for path, val in ((p0, 0.110), (p1, 0.140), (d0, 0.025)):
        joblib.dump({"model": _ConstModel(val), "features": list(ML_FEATURE_NAMES)}, path)

    cfg_path = tmp_path / "hetero_1p1d.json"
    cfg_path.write_text(
        json.dumps(
            {
                "predictor": {
                    "name": "ml",
                    "prefill_stage_database_paths": [str(p0), str(p1)],
                    "database_path": str(d0),
                },
                "scheduler": {"backend_name": "sglang"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    ConfigManager.reset_config_cache()
    ConfigManager._raw_config = None
    try:
        model = ModelInfo(model_path="stub", num_hidden_layers=60, hidden_size=8192)
        hw = AcceleratorInfo(
            name="stub_hw", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
        )
        batch = ScheduleBatch([ScheduleRequest(1024, 0)])

        prefill_pred = ConfigManager.get_inference_time_predictor(
            model,
            hw,
            SchedulerConfig(server_info=SimpleNamespace(pp_size=2)),
            disaggregation_mode="prefill",
        )
        assert prefill_pred.predict_stage_time(batch, pp_rank=0, pp_size=2) == pytest.approx(0.110)
        assert prefill_pred.predict_stage_time(batch, pp_rank=1, pp_size=2) == pytest.approx(0.140)

        decode_pred = ConfigManager.get_inference_time_predictor(
            model,
            hw,
            SchedulerConfig(server_info=SimpleNamespace(pp_size=1)),
            disaggregation_mode="decode",
        )
        assert decode_pred.predict_stage_time(batch, pp_rank=0, pp_size=1) == pytest.approx(0.025)
    finally:
        ConfigManager.reset_config_cache()
        ConfigManager._raw_config = None


def test_extract_kv_layout_and_mamba_state_transfer_offline_and_blocking(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from sglang_simulator.simulation.manager.config import ConfigManager
    from sglang_simulator.simulation.sglang.kv_waves import (
        PrefillChunk,
        extract_kv_layout,
        resolve_wave_options,
        waves_from_chunks,
    )

    # 1. Pure transformer: no state_bytes_per_request key emitted.
    pure_kv_args = SimpleNamespace(
        page_size=64,
        kv_item_lens=[64 * 1024, 64 * 1024],
        state_types=[],
        state_item_lens=[],
    )
    pure_layout = extract_kv_layout(pure_kv_args, chunked_prefill_size=16384)
    assert pure_layout == {
        "page_size": 64,
        "bytes_per_token": 2048.0,
        "chunked_prefill_size": 16384,
    }

    # 2. Hybrid Mamba + page-indexed state: Mamba rides per-request, DSA adds per-token.
    mamba_state_bytes = 64 * 1024 * 1024  # 64 MiB per request
    hybrid_kv_args = SimpleNamespace(
        page_size=64,
        kv_item_lens=[64 * 512, 64 * 512],  # 1024 B/tok full-attn KV
        state_types=[SimpleNamespace(value="mamba"), SimpleNamespace(value="dsa")],
        state_item_lens=[[mamba_state_bytes // 2, mamba_state_bytes // 2], [64 * 256]],
    )
    hybrid_layout = extract_kv_layout(hybrid_kv_args, chunked_prefill_size=128)
    assert hybrid_layout["bytes_per_token"] == pytest.approx(1280.0)
    assert hybrid_layout["state_bytes_per_request"] == mamba_state_bytes

    # 3. OFFLINE waves_from_chunks: state_bytes rides ONLY the final wave.
    opts = resolve_wave_options({}, **hybrid_layout)
    chunks = [
        PrefillChunk(t=0.10, extend_end=128),
        PrefillChunk(t=0.20, extend_end=256),
    ]
    waves = waves_from_chunks(
        chunks, req_id="r1", created_time=0.0, input_length=256, options=opts
    )
    assert len(waves) == 2
    assert waves[0].nbytes == round(128 * 1280.0)
    assert waves[1].nbytes == round(128 * 1280.0) + mamba_state_bytes

    # 4. BLOCKING notify_blocking_prefill_complete: adds state transfer even if rem_tokens == 0.
    cfg_path = tmp_path / "mamba_pd_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "kv_transfer_config": {
                    "bandwidth_gbps": 1.0,  # 1 GB/s -> 100 MB takes 0.100s
                    "alpha_us": 0.0,
                    "bootstrap_alpha_s": 0.0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    ConfigManager.reset_config_cache()
    ConfigManager._raw_config = None
    disaggregation.reset_live_pd_state()
    posted = []
    monkeypatch.setattr(
        disaggregation,
        "_post_room_complete",
        lambda host, port, room, done, **kw: (posted.append((room, done)), True)[1],
    )
    try:
        req = SimpleNamespace(rid="r_mamba", bootstrap_room=77, origin_input_ids=[1] * 64)
        # All 64 tokens sent at t=10.0
        disaggregation.record_blocking_prefill_wave(
            "r_mamba", num_tokens=64, bytes_per_token=1000.0, wave_ready_wall_s=10.0, wave_index=0
        )
        # Complete at t=10.0 with 100_000_000 bytes (100 MB) of Mamba state -> +0.100s
        done = disaggregation.notify_blocking_prefill_complete(
            req,
            bytes_per_token=1000.0,
            bootstrap_port=12345,
            now_wall_s=10.0,
            state_bytes_per_request=100_000_000,
        )
        assert done == pytest.approx(10.0 + 64_000 / 1e9 + 0.100, abs=1e-4)
        assert posted and posted[0][0] == 77
    finally:
        disaggregation.reset_live_pd_state()
        ConfigManager.reset_config_cache()
        ConfigManager._raw_config = None


def test_blocking_notify_preserves_state_on_failure_and_uses_bound_host(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from sglang_simulator.simulation.manager.config import ConfigManager

    cfg_path = tmp_path / "notify_retry_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "kv_transfer_config": {
                    "bandwidth_gbps": 1.0,
                    "alpha_us": 10000.0,
                    "bootstrap_alpha_s": 0.0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    ConfigManager.reset_config_cache()
    ConfigManager._raw_config = None
    disaggregation.reset_live_pd_state()

    attempts = []

    def _flaky_post(host, port, room, done, **_kw):
        attempts.append((host, port, room, done))
        # Fail first 3 attempts (e.g. transient 503), then succeed on 4th.
        return len(attempts) >= 4

    monkeypatch.setattr(disaggregation, "_post_room_complete", _flaky_post)
    try:
        # Simulate bootstrap server registered on a non-127.0.0.1 interface.
        disaggregation._PREFILL_BOOTSTRAP_HOSTS[29999] = "10.20.30.40"
        req = SimpleNamespace(rid="r_retry", bootstrap_room=88, origin_input_ids=[1] * 100)

        # Single scheduler call: attempt 1 fails -> queued to background publisher,
        # which automatically retries until attempt 4 succeeds with the SAME frozen deadline.
        first = disaggregation.notify_blocking_prefill_complete(
            req,
            bytes_per_token=1000.0,
            bootstrap_port=29999,
            now_wall_s=50.0,
        )
        assert first is None
        assert getattr(req, "_sim_pd_notified", False) is True
        assert "r_retry" not in disaggregation._PREFILL_REQ_DONE_AT

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (
            len(attempts) < 4 or disaggregation._PREFILL_COMPLETION_PUBLISHER.pending_count() > 0
        ):
            time.sleep(0.01)

        assert len(attempts) == 4
        assert disaggregation._PREFILL_COMPLETION_PUBLISHER.pending_count() == 0
        assert all(a[0] == "10.20.30.40" for a in attempts)
        assert all(a[3] == pytest.approx(attempts[0][3], abs=1e-9) for a in attempts)

        # Subsequent call on the same request is a no-op.
        again = disaggregation.notify_blocking_prefill_complete(
            req,
            bytes_per_token=1000.0,
            bootstrap_port=29999,
            now_wall_s=60.0,
        )
        assert again is None
        assert len(attempts) == 4
    finally:
        disaggregation.reset_live_pd_state()
        ConfigManager.reset_config_cache()
        ConfigManager._raw_config = None


def test_extract_kv_layout_swa_conditional_dsa_tail_and_unmodeled_warning(caplog):
    import logging
    from types import SimpleNamespace

    from sglang_simulator.simulation.sglang.kv_waves import (
        PrefillChunk,
        compute_request_state_bytes,
        extract_kv_layout,
        resolve_wave_options,
        waves_from_chunks,
    )

    # 1. SWA + BLOCK_SCALE_SWA bounded by state_window_tails (2 pages max = 128 tok).
    swa_kv_args = SimpleNamespace(
        page_size=64,
        kv_item_lens=[64 * 100],
        state_types=[
            SimpleNamespace(value="swa"),
            SimpleNamespace(value="block_scale_swa"),
        ],
        state_item_lens=[[10_000], [1_000]],
        state_window_tails=[128, 128],
    )
    swa_layout = extract_kv_layout(swa_kv_args, chunked_prefill_size=256)
    assert len(swa_layout["window_states"]) == 2
    # 64 tokens -> 1 page (11k); 129 tokens -> window [1,129) spans 3 aligned pages (33k);
    # 512 tokens -> window [384,512) aligns to 2 pages (22k).
    assert compute_request_state_bytes(swa_layout, 64) == 11_000
    assert compute_request_state_bytes(swa_layout, 129) == 33_000
    assert compute_request_state_bytes(swa_layout, 512) == 22_000
    opts = resolve_wave_options({}, **swa_layout)
    waves = waves_from_chunks(
        [PrefillChunk(t=0.1, extend_end=512)],
        req_id="swa_r1",
        created_time=0.0,
        input_length=512,
        options=opts,
    )
    assert waves[0].nbytes == 512 * 100 + 22_000

    # 2. DSA_TAIL: 0 bytes when kpool_use_compress=False; conditional remainder when True.
    dsa_kv_args = SimpleNamespace(
        page_size=64,
        kv_item_lens=[64 * 100],
        state_types=[SimpleNamespace(value="dsa_tail")],
        state_item_lens=[[128_000]],
    )
    dsa_off = extract_kv_layout(
        dsa_kv_args,
        chunked_prefill_size=256,
        kv_pool=SimpleNamespace(kpool_use_compress=False, index_kpool=128),
    )
    assert "dsa_tail_states" not in dsa_off
    assert compute_request_state_bytes(dsa_off, 192) == 0

    dsa_on = extract_kv_layout(
        dsa_kv_args,
        chunked_prefill_size=256,
        kv_pool=SimpleNamespace(
            kpool_use_compress=True, index_kpool=128, tail_extra_slots=0
        ),
    )
    assert compute_request_state_bytes(dsa_on, 256) == 0  # 256 % 128 == 0
    assert compute_request_state_bytes(dsa_on, 192) == 64_000  # 64 / 128 of row

    # 3. Unknown state type logs a warning and is recorded without breaking resolve_wave_options.
    unknown_kv_args = SimpleNamespace(
        page_size=64,
        kv_item_lens=[64 * 100],
        state_types=[SimpleNamespace(value="swa_ring")],
        state_item_lens=[[4096]],
    )
    with caplog.at_level(logging.WARNING):
        unk_layout = extract_kv_layout(unknown_kv_args, chunked_prefill_size=256)
    assert unk_layout["unmodeled_state_types"] == ["swa_ring"]
    assert any("swa_ring" in rec.message for rec in caplog.records)
    assert resolve_wave_options({}, **unk_layout).bytes_per_token == pytest.approx(100.0)


def test_blocking_kv_estimator_uses_accelerator_fallback_and_overlaps_bootstrap(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from sglang_simulator.simulation.manager.config import ConfigManager

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")

    # 1. Omitted / empty kv_transfer_config skips KV transfer modelling (matches OFFLINE).
    empty_cfg_path = tmp_path / "empty_kv_cfg.json"
    empty_cfg_path.write_text(
        json.dumps(
            {
                "platform": {
                    "accelerator": {
                        "name": "stub_hw",
                        "vendor": "stub",
                        "hbm_capacity_gb": 80,
                        "hbm_bandwidth_gb": 2000,
                        "inter_node_bandwidth_gb": 1,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(empty_cfg_path))
    ConfigManager.reset_config_cache()
    ConfigManager._raw_config = None
    disaggregation.reset_live_pd_state()
    try:
        est0, alpha0 = disaggregation._get_prefill_estimator()
        assert est0 is None
        assert alpha0 == 0.0
    finally:
        disaggregation.reset_live_pd_state()
        ConfigManager.reset_config_cache()
        ConfigManager._raw_config = None

    # 2. Non-empty kv_transfer_config without bandwidth_gbps falls back to accelerator 10 GB/s.
    cfg_path = tmp_path / "accel_fallback_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "platform": {
                    "accelerator": {
                        "name": "stub_hw",
                        "vendor": "stub",
                        "hbm_capacity_gb": 80,
                        "hbm_bandwidth_gb": 2000,
                        "inter_node_bandwidth_gb": 10,
                    }
                },
                "kv_transfer_config": {"bootstrap_alpha_s": 0.050, "alpha_us": 5000.0},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    ConfigManager.reset_config_cache()
    ConfigManager._raw_config = None
    disaggregation.reset_live_pd_state()
    monkeypatch.setattr(
        disaggregation, "_post_room_complete", lambda *a, **kw: True
    )
    try:
        est, alpha = disaggregation._get_prefill_estimator()
        assert est is not None
        assert est.bandwidth_source == "accelerator"
        assert est.bandwidth == pytest.approx(10e9)
        assert alpha == pytest.approx(0.050)

        # Prefill took 80ms (> 50ms bootstrap): bootstrap overlapped -> 10.08 + 5ms + 100ms.
        done1 = disaggregation.record_blocking_prefill_wave(
            "r_overlap",
            num_tokens=1000,
            bytes_per_token=1_000_000.0,  # 1 GB -> 0.100s on 10 GB/s
            wave_ready_wall_s=10.08,
            wave_index=0,
            req_created_wall_s=10.00,
        )
        assert done1 == pytest.approx(10.08 + 0.005 + 0.100, abs=1e-6)

        # Two chunks finish BEFORE 50ms bootstrap (at 20.01 & 20.02): merged into ONE
        # wave at 20.05 on completion (single 5ms alpha, matching OFFLINE waves_from_chunks).
        disaggregation.record_blocking_prefill_wave(
            "r_early_merge",
            num_tokens=500,
            bytes_per_token=1_000_000.0,
            wave_ready_wall_s=20.01,
            wave_index=0,
            req_created_wall_s=20.00,
        )
        disaggregation.record_blocking_prefill_wave(
            "r_early_merge",
            num_tokens=500,
            bytes_per_token=1_000_000.0,
            wave_ready_wall_s=20.02,
            wave_index=1,
            req_created_wall_s=20.00,
        )
        req_merge = SimpleNamespace(
            rid="r_early_merge",
            bootstrap_room=55,
            origin_input_ids=[1] * 1000,
            _sim_created_wall_s=20.00,
        )
        done2 = disaggregation.notify_blocking_prefill_complete(
            req_merge,
            bytes_per_token=1_000_000.0,
            bootstrap_port=12345,
            now_wall_s=20.02,
        )
        # Single merged wave: 20.05 + 0.005 (one alpha!) + 0.100 = 20.155.
        assert done2 == pytest.approx(20.05 + 0.005 + 0.100, abs=1e-6)
    finally:
        disaggregation.reset_live_pd_state()
        ConfigManager.reset_config_cache()
        ConfigManager._raw_config = None


def test_blocking_mamba_state_piggybacks_final_wave_single_alpha(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sglang_simulator.simulation.manager.config import ConfigManager

    cfg_path = tmp_path / "single_wave_state_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "kv_transfer_config": {
                    "bandwidth_gbps": 1.0,
                    "alpha_us": 10000.0,  # 10 ms per wave
                    "bootstrap_alpha_s": 0.0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    ConfigManager.reset_config_cache()
    ConfigManager._raw_config = None
    disaggregation.reset_live_pd_state()
    posted = []
    monkeypatch.setattr(
        disaggregation,
        "_post_room_complete",
        lambda host, port, room, done, **kw: (posted.append((room, done)), True)[1],
    )
    try:
        req = SimpleNamespace(rid="r_piggy", bootstrap_room=99, origin_input_ids=[1] * 100)
        # Final chunk wave carries both KV tokens and 50 MB state in a single wave.
        disaggregation.record_blocking_prefill_wave(
            "r_piggy",
            num_tokens=100,
            bytes_per_token=100_000.0,  # 10 MB
            wave_ready_wall_s=10.0,
            wave_index=0,
            extra_bytes=50_000_000,  # 50 MB
        )
        # notify_blocking_prefill_complete must NOT emit a 2nd wave or add a 2nd alpha_us!
        done = disaggregation.notify_blocking_prefill_complete(
            req,
            bytes_per_token=100_000.0,
            bootstrap_port=12345,
            now_wall_s=10.0,
            state_bytes_per_request=50_000_000,
        )
        # Expected: 10.0 + 0.010 (single alpha) + 0.060 (60 MB @ 1 GB/s) = 10.070.
        assert done == pytest.approx(10.070, abs=1e-6)
        assert posted == [(99, pytest.approx(10.070, abs=1e-6))]
    finally:
        disaggregation.reset_live_pd_state()
        ConfigManager.reset_config_cache()
        ConfigManager._raw_config = None


def test_blocking_decode_batch_status_and_nonblocking_poller(monkeypatch):
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    disaggregation.reset_live_pd_state()
    port = _free_port()
    srv = disaggregation._SimulationBootstrapServer(host="127.0.0.1", port=port)
    try:
        ts1 = time.time() + 0.02
        ts2 = time.time() + 0.04
        assert disaggregation._post_room_complete("127.0.0.1", port, 101, ts1) is True
        assert disaggregation._post_room_complete("127.0.0.1", port, 102, ts2) is True

        # Batch HTTP endpoint resolves ready rooms in one GET.
        batch = disaggregation._query_rooms_status_batch(
            "127.0.0.1", port, [101, 102, 103], {}
        )
        assert set(batch.keys()) == {101, 102}
        assert batch[101] == pytest.approx(ts1, abs=1e-4)
        assert batch[102] == pytest.approx(ts2, abs=1e-4)

        # Non-blocking background poller resolves both rooms asynchronously.
        t0 = time.monotonic()
        assert disaggregation._DECODE_ROOM_POLLER.register_and_check("127.0.0.1", port, 101) is None
        assert disaggregation._DECODE_ROOM_POLLER.register_and_check("127.0.0.1", port, 102) is None
        assert (time.monotonic() - t0) < 0.05

        deadline = time.monotonic() + 1.0
        got1 = got2 = None
        while time.monotonic() < deadline and (got1 is None or got2 is None):
            if got1 is None:
                got1 = disaggregation._DECODE_ROOM_POLLER.register_and_check("127.0.0.1", port, 101)
            if got2 is None:
                got2 = disaggregation._DECODE_ROOM_POLLER.register_and_check("127.0.0.1", port, 102)
            time.sleep(0.005)
        assert got1 == pytest.approx(ts1, abs=1e-4)
        assert got2 == pytest.approx(ts2, abs=1e-4)

        # Terminal KVPoll.Failed must unregister and NOT leak rooms into the poller.
        from types import SimpleNamespace
        from sglang.srt.disaggregation.base.conn import KVPoll

        class _FakeQueue:
            def __init__(self, items, polls):
                self.queue = SimpleNamespace(items=lambda: items)
                self._polls = polls

            def _poll_with_metadata_gate(self):
                return list(self._polls)

            def _poll_with_staging(self):
                return list(self._polls)

        disaggregation.C_DecodeTransferQueueHook.hook(_FakeQueue)
        failed_req = SimpleNamespace(
            req=SimpleNamespace(
                rid="r_fail",
                bootstrap_room=999,
                _sim_bootstrap_host="127.0.0.1",
                _sim_bootstrap_port=port,
            )
        )
        fq = _FakeQueue([failed_req], [KVPoll.Failed])
        assert fq._poll_with_metadata_gate() == [KVPoll.Failed]
        with disaggregation._DECODE_ROOM_POLLER._lock:
            assert 999 not in disaggregation._DECODE_ROOM_POLLER._pending.get(
                ("127.0.0.1", port), set()
            )
    finally:
        disaggregation.reset_live_pd_state()
        srv.shutdown()


def test_stage_database_paths_defers_missing_fallback_database_path(tmp_path):
    from types import SimpleNamespace

    import joblib
    from sglang_simulator.simulation.types import SchedulerConfig
    from sglang_simulator.spec import AcceleratorInfo, ModelInfo
    from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest
    from sglang_simulator.time_predictor.ml import MLTimePredictor
    from sglang_simulator.time_predictor.ml_features import ML_FEATURE_NAMES
    from sglang_simulator.time_predictor.replay import ReplayTimePredictor

    model = ModelInfo(model_path="stub", num_hidden_layers=60, hidden_size=8192)
    hw = AcceleratorInfo(
        name="stub_hw", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
    )
    cfg = SchedulerConfig(server_info=SimpleNamespace(pp_size=2))
    batch = ScheduleBatch([ScheduleRequest(128, 0)])
    missing_path = str(tmp_path / "missing_other_role.pkl")

    p0 = tmp_path / "s0.pkl"
    p1 = tmp_path / "s1.pkl"
    joblib.dump({"model": _ConstModel(0.04), "features": list(ML_FEATURE_NAMES)}, p0)
    joblib.dump({"model": _ConstModel(0.06), "features": list(ML_FEATURE_NAMES)}, p1)
    ml_pred = MLTimePredictor(
        model,
        hw,
        cfg,
        database_path=missing_path,
        stage_database_paths=[str(p0), str(p1)],
    )
    assert ml_pred.predict_stage_time(batch, pp_rank=0, pp_size=2) == pytest.approx(0.04)
    assert ml_pred.predict_stage_time(batch, pp_rank=1, pp_size=2) == pytest.approx(0.06)

    key = json.dumps([[128, 0]])
    r0 = tmp_path / "r0.json"
    r1 = tmp_path / "r1.json"
    r0.write_text(json.dumps({key: 0.03}), encoding="utf-8")
    r1.write_text(json.dumps({key: 0.05}), encoding="utf-8")
    replay_pred = ReplayTimePredictor(
        model,
        hw,
        cfg,
        database_path=missing_path,
        stage_database_paths=[str(r0), str(r1)],
    )
    assert replay_pred.predict_stage_time(batch, pp_rank=0, pp_size=2) == pytest.approx(0.03)
    assert replay_pred.predict_stage_time(batch, pp_rank=1, pp_size=2) == pytest.approx(0.05)

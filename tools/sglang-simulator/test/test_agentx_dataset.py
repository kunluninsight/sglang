"""Tests for AgentX dataset loaders, mixed-batch ML v2 features, and Replay KNN."""

from __future__ import annotations

import json
from types import SimpleNamespace

import joblib
import pytest
from sglang_simulator.dataset.agentx import (
    export_agentx_to_autobench_jsonl,
    load_agentx_tokenized,
    load_agentx_weka,
    synthesize_hash_block_tokens,
)
from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec.accelerator import AcceleratorInfo
from sglang_simulator.spec.model import ModelInfo
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest
from sglang_simulator.time_predictor.ml import MLTimePredictor
from sglang_simulator.time_predictor.ml_features import (
    ML_FEATURE_NAMES_V2,
    extract_ml_features_for_schema,
)
from sglang_simulator.time_predictor.replay import ReplayTimePredictor


class _LinearLastFeatureRegressor:
    """Trivial picklable regressor returning a linear function of v2 features."""

    def __init__(self, scale: float):
        self.scale = scale

    def predict(self, rows):
        return [self.scale * (1.0 + row[-1]) for row in rows]


def test_weka_loader_preserves_prefix_sharing_and_isolates_local_scope(tmp_path):
    traj_a = {
        "id": "traj_a",
        "block_size": 64,
        "hash_id_scope": "local",
        "requests": [
            {"t": 0.0, "in": 128, "out": 10, "hash_ids": [0, 1], "api_time": 1.0},
            {
                "t": 2.5,
                "in": 200,
                "out": 20,
                "hash_ids": [0, 1, 2],
                "api_time": 1.5,
                "think_time": 1.5,
            },
            {
                "t": 5.0,
                "type": "subagent",
                "agent_id": "sa_1",
                "requests": [
                    {
                        "t": 5.2,
                        "in": 192,
                        "out": 15,
                        "hash_ids": [0, 1, 9],
                        "api_time": 1.0,
                        "think_time": 0.2,
                    }
                ],
            },
        ],
    }
    traj_b = {
        "id": "traj_b",
        "block_size": 64,
        "hash_id_scope": "local",
        "requests": [
            {"t": 0.0, "in": 128, "out": 10, "hash_ids": [0, 1], "api_time": 1.0},
        ],
    }
    (tmp_path / "traj_a.json").write_text(json.dumps(traj_a), encoding="utf-8")
    (tmp_path / "traj_b.json").write_text(json.dumps(traj_b), encoding="utf-8")

    sessions = load_agentx_weka(
        tmp_path,
        window_starts_ms={"traj_a": 2000.0, "traj_b": 0.0},
        emit_warmup_turn=True,
        think_time_cap_s=10.0,
    )
    assert len(sessions) == 2
    sess_a, sess_b = sessions
    assert sess_a.session_id == "traj_a"
    assert sess_a.warmup_turn is not None
    assert sess_a.warmup_turn.prompt_tokens == 128
    assert len(sess_a.turns) == 2
    # Turn 0 (in=200) and subagent turn 1 (in=192) share blocks [0, 1] -> 128 tokens
    assert sess_a.warmup_turn.input_ids[:128] == sess_a.turns[0].input_ids[:128]
    assert sess_a.turns[0].input_ids[:128] == sess_a.turns[1].input_ids[:128]
    assert len(sess_a.turns[0].input_ids) == 200
    assert sess_a.turns[1].stream_id == "root/sa_1"
    # Local hash_id_scope isolates traj_a and traj_b even with identical hash_ids=[0,1]
    assert sess_a.warmup_turn.input_ids[:64] != sess_b.turns[0].input_ids[:64]

    # Autobench export round-trips cleanly
    jsonl_path = tmp_path / "export.jsonl"
    count = export_agentx_to_autobench_jsonl(sessions, jsonl_path, include_warmup=True)
    assert count == 4
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    assert rows[0]["prompt_len"] == 128


def test_tokenized_agentx_loader(tmp_path):
    doc = {
        "num_sessions": 1,
        "theoretical_session_lcp_hit_rate": 0.85,
        "sessions": [
            {
                "session_id": "s0",
                "turns": [
                    {
                        "turn_idx": 0,
                        "input_ids": [10, 11, 12, 13],
                        "prompt_tokens": 4,
                        "max_tokens": 32,
                        "lcp_with_prev_turn": 0,
                    },
                    {
                        "turn_idx": 1,
                        "input_ids": [10, 11, 12, 13, 14, 15],
                        "prompt_tokens": 6,
                        "max_tokens": 64,
                        "lcp_with_prev_turn": 4,
                    },
                ],
            }
        ],
    }
    p = tmp_path / "tok.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    sessions = load_agentx_tokenized(p, max_output_tokens=40)
    assert len(sessions) == 1
    assert [t.output_tokens for t in sessions[0].turns] == [32, 40]
    assert sessions[0].turns[1].input_ids[:4] == sessions[0].turns[0].input_ids


def test_ml_v2_features_and_per_mode_calibration(tmp_path):
    feats = extract_ml_features_for_schema(
        [1, 1, 2048], [50000, 60000, 100000], ML_FEATURE_NAMES_V2
    )
    assert len(feats) == 24
    # Last 6 v2 features: num_decode=2, num_prefill=1, sum_decode_past=110000,
    # sum_prefill_extend=2048, sum_prefill_past=100000, is_mixed=1
    assert feats[-6:] == [2, 1, 110000, 2048, 100000, 1]

    p0 = tmp_path / "pp0_v2.pkl"
    p1 = tmp_path / "pp1_v2.pkl"
    joblib.dump(
        {"model": _LinearLastFeatureRegressor(0.010), "features": list(ML_FEATURE_NAMES_V2)},
        p0,
    )
    joblib.dump(
        {"model": _LinearLastFeatureRegressor(0.015), "features": list(ML_FEATURE_NAMES_V2)},
        p1,
    )
    model = ModelInfo(model_path="stub", num_hidden_layers=60, hidden_size=8192)
    hw = AcceleratorInfo(
        name="stub_hw", vendor="stub", hbm_capacity_gb=264, hbm_bandwidth_gb=8000
    )
    cfg = SchedulerConfig(server_info=SimpleNamespace(pp_size=2))
    pred = MLTimePredictor(
        model,
        hw,
        cfg,
        stage_database_paths=[str(p0), str(p1)],
        latency_scale=1.05,
        decode_latency_scale=1.20,
        extend_step_overhead_ms=2.0,
        decode_step_overhead_ms=1.5,
        pp_comm_ms=8.85,
        decode_pp_comm_ms=2.42,
    )
    decode_batch = ScheduleBatch([ScheduleRequest(1, 50000), ScheduleRequest(1, 60000)])
    mixed_batch = ScheduleBatch(
        [ScheduleRequest(1, 50000), ScheduleRequest(2048, 100000)]
    )
    # decode: is_mixed=0 -> raw=0.010 -> 0.010*1.20 + 0.0015 = 0.0135
    assert pred.predict_stage_time(decode_batch, pp_rank=0, pp_size=2) == pytest.approx(
        0.0135
    )
    # mixed (prefill): is_mixed=1 -> raw=0.015*2=0.030 -> 0.030*1.05 + 0.002 = 0.0335
    assert pred.predict_stage_time(mixed_batch, pp_rank=1, pp_size=2) == pytest.approx(
        0.0335
    )
    assert pred.predict_pp_comm_time(decode_batch, 0, 1, pp_size=2) == pytest.approx(
        0.00242
    )
    assert pred.predict_pp_comm_time(mixed_batch, 0, 1, pp_size=2) == pytest.approx(
        0.00885
    )


def test_replay_knn_separates_decode_and_extend_modes(tmp_path):
    table = {
        json.dumps([[1, 80000], [1, 80000]]): 0.012,
        json.dumps([[16384, 80000]]): 0.750,
    }
    p = tmp_path / "replay.json"
    p.write_text(json.dumps(table), encoding="utf-8")

    model = ModelInfo(model_path="stub", num_hidden_layers=60, hidden_size=8192)
    hw = AcceleratorInfo(
        name="stub_hw", vendor="stub", hbm_capacity_gb=264, hbm_bandwidth_gb=8000
    )
    cfg = SchedulerConfig(server_info=SimpleNamespace(pp_size=1))
    pred = ReplayTimePredictor(
        model,
        hw,
        cfg,
        database_path=str(p),
        miss_strategy="knn",
        miss_knn_k=1,
        latency_scale=1.04,
        decode_latency_scale=1.10,
        decode_step_overhead_ms=1.0,
    )
    # Unseen decode batch must match decode partition (0.012), never extend (0.750)
    unseen_decode = ScheduleBatch([ScheduleRequest(1, 90000)])
    assert pred.predict_infer_time(unseen_decode) == pytest.approx(0.012 * 1.10 + 0.001)
    # Unseen extend batch must match extend partition (0.750)
    unseen_extend = ScheduleBatch([ScheduleRequest(8192, 90000)])
    assert pred.predict_infer_time(unseen_extend) == pytest.approx(0.750 * 1.04)


def test_synthesize_hash_block_tokens_deterministic_length():
    t1 = synthesize_hash_block_tokens("s1", [10, 20, 30], 195, block_size=64, turn_salt=0)
    t2 = synthesize_hash_block_tokens("s1", [10, 20, 30], 195, block_size=64, turn_salt=1)
    assert len(t1) == 195
    assert t1[:192] == t2[:192]
    assert t1[192:] != t2[192:]


def test_agentx_replay_fails_on_sse_error_abort_zero_tokens_and_flush_errors():
    import asyncio

    from aiohttp import web
    from sglang_simulator.dataset.agentx import (
        AgentXSession,
        AgentXTurn,
        replay_agentx_1p1d_sessions,
        replay_agentx_sessions,
    )

    state = {
        "flush_status": 200,
        "require_key": None,
        "flush_calls": 0,
        "generate_calls": 0,
        "sse_body": b"",
    }

    async def handle_flush(request):
        state["flush_calls"] += 1
        if state["require_key"] is not None:
            auth = request.headers.get("Authorization")
            if auth != f"Bearer {state['require_key']}":
                return web.Response(status=401, text="unauthorized")
        return web.Response(status=state["flush_status"], text="flush_resp")

    async def handle_generate(request):
        state["generate_calls"] += 1
        body = await request.json()
        if not body.get("stream", False):
            return web.json_response({"meta_info": {"prompt_tokens": 4, "cached_tokens": 0}})
        return web.Response(
            status=200,
            body=state["sse_body"],
            headers={"Content-Type": "text/event-stream"},
        )

    sessions = [
        AgentXSession(
            session_id="s_err",
            turns=[AgentXTurn(turn_idx=0, input_ids=[1, 2, 3, 4], prompt_tokens=4, output_tokens=4)],
        )
    ]

    async def _run_cases():
        app = web.Application()
        app.router.add_post("/flush_cache", handle_flush)
        app.router.add_post("/generate", handle_generate)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        try:
            # 1. Flush 401 fails fast on attempt 1 and NEVER starts /generate.
            state.update(flush_status=200, require_key="secret", flush_calls=0, generate_calls=0)
            with pytest.raises(RuntimeError, match="401"):
                await replay_agentx_sessions(base, sessions, flush_cache_before=True)
            assert state["flush_calls"] == 1
            assert state["generate_calls"] == 0

            # 2. Flush succeeds when admin_api_key is provided; SSE error payload raises.
            state.update(
                flush_status=200,
                require_key="secret",
                flush_calls=0,
                generate_calls=0,
                sse_body=b'data: {"error": "backend failure"}\n\n',
            )
            with pytest.raises(RuntimeError, match="backend failure"):
                await replay_agentx_sessions(
                    base, sessions, flush_cache_before=True, admin_api_key="secret"
                )
            assert state["flush_calls"] == 1
            assert state["generate_calls"] == 1

            # 3. SSE finish_reason abort raises.
            state.update(
                require_key=None,
                sse_body=b'data: {"meta_info": {"completion_tokens": 1, "finish_reason": {"type": "abort", "message": "oom"}}}\n\n',
            )
            with pytest.raises(RuntimeError, match="aborted"):
                await replay_agentx_sessions(base, sessions, flush_cache_before=False)

            # 4. 0-token stream raises in both single-server and 1P1D modes.
            state["sse_body"] = b"data: [DONE]\n\n"
            with pytest.raises(RuntimeError, match="0 completion tokens"):
                await replay_agentx_sessions(base, sessions, flush_cache_before=False)
            with pytest.raises(RuntimeError, match="0 completion tokens"):
                await replay_agentx_1p1d_sessions(
                    base, base, "127.0.0.1", 12345, sessions, flush_cache_before=False
                )

            # 5. Truncated stream (1/4 tokens then EOF without [DONE], and 1/4 + [DONE]) raises.
            state["sse_body"] = (
                b'data: {"meta_info": {"completion_tokens": 1, "prompt_tokens": 4}}\n\n'
            )
            with pytest.raises(RuntimeError, match="before \\[DONE\\]"):
                await replay_agentx_sessions(base, sessions, flush_cache_before=False)
            with pytest.raises(RuntimeError, match="before \\[DONE\\]"):
                await replay_agentx_1p1d_sessions(
                    base, base, "127.0.0.1", 12345, sessions, flush_cache_before=False
                )

            state["sse_body"] = (
                b'data: {"meta_info": {"completion_tokens": 1, "prompt_tokens": 4}}\n\n'
                b"data: [DONE]\n\n"
            )
            with pytest.raises(RuntimeError, match="truncated output: 1/4"):
                await replay_agentx_sessions(base, sessions, flush_cache_before=False)
            with pytest.raises(RuntimeError, match="truncated output: 1/4"):
                await replay_agentx_1p1d_sessions(
                    base, base, "127.0.0.1", 12345, sessions, flush_cache_before=False
                )

            # 6. Normal complete 4/4 stream with [DONE] succeeds.
            state["sse_body"] = (
                b'data: {"meta_info": {"completion_tokens": 1, "prompt_tokens": 4}}\n\n'
                b'data: {"meta_info": {"completion_tokens": 4, "prompt_tokens": 4, "finish_reason": {"type": "length"}}}\n\n'
                b"data: [DONE]\n\n"
            )
            ok_single = await replay_agentx_sessions(
                base, sessions, flush_cache_before=False
            )
            assert ok_single["num_turns"] == 1
            assert ok_single["total_output_tokens"] == 4
            ok_1p1d = await replay_agentx_1p1d_sessions(
                base, base, "127.0.0.1", 12345, sessions, flush_cache_before=False
            )
            assert ok_1p1d["num_turns"] == 1
            assert ok_1p1d["total_output_tokens"] == 4

            # 7. 1P1D flush 401 names failing role and never starts /generate.
            state.update(require_key="secret", flush_calls=0, generate_calls=0)
            with pytest.raises(RuntimeError, match="prefill.*401"):
                await replay_agentx_1p1d_sessions(
                    base, base, "127.0.0.1", 12345, sessions, flush_cache_before=True
                )
            assert state["flush_calls"] == 1
            assert state["generate_calls"] == 0
        finally:
            await runner.cleanup()

    asyncio.run(_run_cases())

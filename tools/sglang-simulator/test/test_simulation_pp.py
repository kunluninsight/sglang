import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from sglang_simulator.simulation.sglang.forward_timing import (
    SIM_PP_TIMING_KEY,
    ForwardClock,
    ForwardTiming,
)
from sglang_simulator.simulation.sglang.parallel import simulation_server_args
from sglang_simulator.simulation.types import SchedulerConfig, SimulationMode
from sglang_simulator.spec import AcceleratorInfo, ModelInfo
from sglang_simulator.time_predictor.base import (
    InferTimePredictor,
    ScheduleBatch,
    ScheduleRequest,
    stage_layer_weight,
)
from sglang_simulator.time_predictor.replay import ReplayTimePredictor

ASSETS = Path(__file__).parent / "assets"
SGLANG_ROOT = Path(__file__).parents[3]
BENCH_SERVING = SGLANG_ROOT / "benchmark" / "simulator" / "bench_serving.py"
EXAMPLES = Path(__file__).parent.parent / "examples"
ADMIN_API_KEY = "sk-admin-for-pp-test"


class _StubPredictor(InferTimePredictor):
    def __init__(self, stage_times: list[float], pp_comm_ms: float = 0.0):
        model = ModelInfo(
            model_path="stub",
            num_hidden_layers=len(stage_times) * 10,
            hidden_size=4096,
        )
        hw = AcceleratorInfo(
            name="stub_hw", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
        )
        cfg = SchedulerConfig(server_info=SimpleNamespace(pp_size=len(stage_times)))
        super().__init__(model, hw, cfg, pp_comm_ms=pp_comm_ms)
        self._stage_times = stage_times

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        return sum(self._stage_times) if batch.reqs else 0.0

    def predict_stage_time(
        self, batch: ScheduleBatch, pp_rank: int = 0, pp_size: int = 1
    ) -> float:
        return self._stage_times[pp_rank] if batch.reqs else 0.0


def _fake_forward_batch(extend_lens: list[int], prefix_lens: list[int]):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: True, is_decode=lambda: False),
        extend_seq_lens_cpu=extend_lens,
        extend_prefix_lens_cpu=prefix_lens,
    )


def test_stage_layer_weight_splits(monkeypatch):
    monkeypatch.delenv("SGLANG_PP_LAYER_PARTITION", raising=False)
    assert stage_layer_weight(36, 0, 2) == pytest.approx(0.5)
    assert stage_layer_weight(36, 1, 2) == pytest.approx(0.5)

    # 94 layers across 4 stages -> 23, 23, 24, 24 (matches native get_pp_indices).
    weights = [stage_layer_weight(94, r, 4) for r in range(4)]
    assert weights == pytest.approx([23 / 94, 23 / 94, 24 / 94, 24 / 94])
    assert sum(weights) == pytest.approx(1.0)

    # Honors SGLANG_PP_LAYER_PARTITION when set.
    monkeypatch.setenv("SGLANG_PP_LAYER_PARTITION", "20,24,25,25")
    part_weights = [stage_layer_weight(94, r, 4) for r in range(4)]
    assert part_weights == pytest.approx([20 / 94, 24 / 94, 25 / 94, 25 / 94])
    monkeypatch.delenv("SGLANG_PP_LAYER_PARTITION", raising=False)

    # Explicit normalized weights
    assert stage_layer_weight(36, 0, 2, stage_weights=[1.0, 3.0]) == pytest.approx(0.25)
    assert stage_layer_weight(36, 1, 2, stage_weights=[1.0, 3.0]) == pytest.approx(0.75)

    with pytest.raises(ValueError):
        stage_layer_weight(36, 2, 2)
    with pytest.raises(ValueError):
        stage_layer_weight(36, 0, 2, stage_weights=[1.0])


def test_forward_clock_pp_overlap_and_bottleneck(monkeypatch):
    # Stage 0 = 10ms, Stage 1 = 15ms, P2P comm = 2ms
    predictor = _StubPredictor([0.010, 0.015], pp_comm_ms=2.0)
    clock0 = ForwardClock(predictor, SimulationMode.BLOCKING, pp_rank=0, pp_size=2)
    clock1 = ForwardClock(predictor, SimulationMode.BLOCKING, pp_rank=1, pp_size=2)

    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    batch_a = _fake_forward_batch([16], [0])
    batch_b = _fake_forward_batch([16], [0])

    # Microbatch A enters stage 0 at t=100.000
    t_a0 = clock0.launch(batch_a)
    assert t_a0.ready_at == pytest.approx(100.010)
    payload_a0 = t_a0.to_pp_payload()
    assert SIM_PP_TIMING_KEY  # sanity check constant is non-empty

    # Microbatch A enters stage 1 at t=100.001 (host launched early, waits for stage0 + comm)
    now[0] = 100.001
    t_a1 = clock1.launch(batch_a, upstream_pp=payload_a0)
    assert t_a1.ready_at == pytest.approx(100.010 + 0.002 + 0.015)
    assert t_a1.stage_durations == pytest.approx((0.010, 0.015))
    assert t_a1.comm_duration == pytest.approx(0.002)
    assert t_a1.duration == pytest.approx(0.027)

    # Microbatch B enters stage 0 immediately at t=100.002 (serial on stage 0 -> starts at 100.010)
    now[0] = 100.002
    t_b0 = clock0.launch(batch_b)
    assert t_b0.ready_at == pytest.approx(100.020)

    # Microbatch B arrives at stage 1: upstream+comm=100.022, stage1 busy until 100.027 -> starts 100.027
    now[0] = 100.003
    t_b1 = clock1.launch(batch_b, upstream_pp=t_b0.to_pp_payload())
    assert t_b1.ready_at == pytest.approx(100.027 + 0.015)
    # 2 microbatches span 42ms total, not 2 * 27ms = 54ms
    assert (t_b1.ready_at - 100.0) == pytest.approx(0.042)

    # Roundtrip payload reconstruction preserves timing fields without tensors
    reconstructed = ForwardTiming.from_pp_payload(
        t_b1.to_pp_payload(), mode=SimulationMode.BLOCKING
    )
    assert reconstructed.ready_at == pytest.approx(t_b1.ready_at)
    assert reconstructed.stage_durations == pytest.approx((0.010, 0.015))
    assert reconstructed.comm_duration == pytest.approx(0.002)
    assert reconstructed.batch.request_info() == [[16, 0]]


def test_forward_clock_pp_cross_node_reanchors_monotonic_clock(monkeypatch):
    # Node 0 has a completely different CLOCK_MONOTONIC epoch than Node 1.
    predictor = _StubPredictor([0.010, 0.015], pp_comm_ms=2.0)
    clock0 = ForwardClock(
        predictor, SimulationMode.BLOCKING, pp_rank=0, pp_size=2, node_rank=0
    )
    clock1 = ForwardClock(
        predictor, SimulationMode.BLOCKING, pp_rank=1, pp_size=2, node_rank=1
    )

    node0_now = [900_000.0]
    node1_now = [50.0]
    wall_now = [1_700_000_000.0]
    batch = _fake_forward_batch([16], [0])

    # Stage 0 launches on Node 0 (remaining = 10ms) and serializes payload.
    monkeypatch.setattr(time, "monotonic", lambda: node0_now[0])
    monkeypatch.setattr(time, "time", lambda: wall_now[0])
    t0 = clock0.launch(batch)
    payload0 = t0.to_pp_payload(node_rank=0)
    assert payload0["node_rank"] == 0
    assert payload0["remaining"] == pytest.approx(0.010)
    assert payload0["ready_wall_s"] == pytest.approx(wall_now[0] + 0.010)

    # Simulate 6ms queue/transit delay before Node 1 pops payload0: Node 1 must
    # subtract the already-elapsed 6ms rather than re-waiting full 10ms!
    wall_now[0] += 0.006
    node1_now[0] += 0.006
    monkeypatch.setattr(time, "monotonic", lambda: node1_now[0])
    t1 = clock1.launch(batch, upstream_pp=payload0)
    # Upstream ready at wall_0 + 0.010 + 0.002 = wall_0 + 0.012 -> only 6ms left.
    assert t1.ready_at == pytest.approx(node1_now[0] + 0.006 + 0.015)

    # Return payload from Node 1 -> Node 0 also subtracts transit/queue delay.
    payload1 = t1.to_pp_payload(node_rank=1)
    assert payload1["remaining"] == pytest.approx(0.021, abs=1e-6)
    wall_now[0] += 0.010  # 10ms elapsed while sitting in comm queue
    node0_now[0] += 0.016
    monkeypatch.setattr(time, "monotonic", lambda: node0_now[0])
    reconstructed = ForwardTiming.from_pp_payload(
        payload1, mode=SimulationMode.BLOCKING, local_node_rank=0
    )
    assert reconstructed.ready_at == pytest.approx(node0_now[0] + 0.011, abs=1e-6)

    # If the payload sat past its deadline, remaining wait clamps cleanly to 0.
    wall_now[0] += 1.0
    node0_now[0] += 1.0
    expired = ForwardTiming.from_pp_payload(
        payload1, mode=SimulationMode.BLOCKING, local_node_rank=0
    )
    assert expired.ready_at == pytest.approx(node0_now[0])


def test_forward_clock_pp_cross_node_slow_predictor_matches_same_node(monkeypatch):
    # Upstream ready in 20ms, stage 1 compute = 15ms, local predictor takes 8ms.
    # Cross-node must finish at +35ms (same as same-node), NOT +27ms!
    mono = [500.0]
    wall = [1_700_000_000.0]
    monkeypatch.setattr(time, "monotonic", lambda: mono[0])
    monkeypatch.setattr(time, "time", lambda: wall[0])

    class _SlowStage1Predictor(_StubPredictor):
        def predict_stage_time(self, batch, *, pp_rank, pp_size):
            if pp_rank == 1:
                mono[0] += 0.008
                wall[0] += 0.008
            return super().predict_stage_time(batch, pp_rank=pp_rank, pp_size=pp_size)

    pred = _SlowStage1Predictor([0.020, 0.015], pp_comm_ms=0.0)
    batch = _fake_forward_batch([16], [0])

    # Same-node reference
    c0_same = ForwardClock(pred, SimulationMode.BLOCKING, pp_rank=0, pp_size=2, node_rank=0)
    c1_same = ForwardClock(pred, SimulationMode.BLOCKING, pp_rank=1, pp_size=2, node_rank=0)
    t0_same = c0_same.launch(batch)
    t1_same = c1_same.launch(batch, upstream_pp=t0_same.to_pp_payload(node_rank=0))
    same_node_end = t1_same.ready_at - 500.0

    # Cross-node with identical wall clock + slow predictor
    mono[0] = 500.0
    wall[0] = 1_700_000_000.0
    c0_cross = ForwardClock(pred, SimulationMode.BLOCKING, pp_rank=0, pp_size=2, node_rank=0)
    c1_cross = ForwardClock(pred, SimulationMode.BLOCKING, pp_rank=1, pp_size=2, node_rank=1)
    t0_cross = c0_cross.launch(batch)
    t1_cross = c1_cross.launch(batch, upstream_pp=t0_cross.to_pp_payload(node_rank=0))
    cross_node_end = t1_cross.ready_at - 500.0

    assert same_node_end == pytest.approx(0.035, abs=1e-6)
    assert cross_node_end == pytest.approx(same_node_end, abs=1e-6)


def test_repair_tensor_metadata_module_runs_without_cpu_engine(monkeypatch):
    import types

    from sglang_simulator.simulation.sglang import hook_bootstrap, parallel

    fake_tm = type("TensorMetadata", (), {})
    fake_tm.__module__ = "collections"
    fake_mod = types.ModuleType("sglang.srt.distributed.parallel_state")
    fake_mod.TensorMetadata = fake_tm
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed.parallel_state", fake_mod)
    monkeypatch.setenv("SGLANG_USE_CPU_ENGINE", "0")
    monkeypatch.setattr(hook_bootstrap, "_HOOKS_INSTALLED", False)
    try:
        hook_bootstrap.install_simulator_hooks()
        assert fake_tm.__module__ == "sglang.srt.distributed.parallel_state"
    finally:
        monkeypatch.setattr(hook_bootstrap, "_HOOKS_INSTALLED", False)
        parallel.repair_tensor_metadata_module()


def test_cpu_meta_quant_compat_overrides_readonly_platform_context():
    from sglang.srt.runtime_context import get_platform
    from sglang_simulator.simulation.sglang.model_runner import _cpu_meta_quant_compat

    platform = get_platform()
    orig_blackwell = platform.is_blackwell
    orig_sm100 = platform.is_sm100
    with _cpu_meta_quant_compat("cpu"):
        assert platform.is_blackwell is True
        assert platform.is_sm100 is True
    assert platform.is_blackwell == orig_blackwell
    assert platform.is_sm100 == orig_sm100


class _ConstTagReg:
    def __init__(self, val: float):
        self.val = val

    def predict(self, rows):
        return [self.val for _ in rows]


def test_single_token_extend_not_misclassified_as_decode(tmp_path):
    import joblib
    from sglang_simulator.simulation.sglang.forward_timing import (
        _extract_schedule_batch,
    )
    from sglang_simulator.time_predictor.ml import MLTimePredictor
    from sglang_simulator.time_predictor.ml_features import (
        ML_FEATURE_NAMES_V2,
        extract_ml_features_for_schema,
    )

    ext_one = _fake_forward_batch([1], [1023])
    sb_ext = _extract_schedule_batch(ext_one)
    assert sb_ext.forward_mode == "extend"
    assert sb_ext.is_decode() is False
    assert sb_ext.is_prefill() is True

    # v2 features must treat [1, 1023] and [1, 12] in pure EXTEND as prefill, not mixed/decode.
    v2_one = extract_ml_features_for_schema(
        [1], [1023], ML_FEATURE_NAMES_V2, forward_mode="extend"
    )
    assert v2_one[16:18] == [0, 1]  # is_decode=0, is_prefill=1
    assert v2_one[-6:] == [0, 1, 0, 1, 1023, 0]

    v2_two = extract_ml_features_for_schema(
        [1, 12], [1023, 0], ML_FEATURE_NAMES_V2, forward_mode="extend"
    )
    assert v2_two[-6:] == [0, 2, 0, 13, 1023, 0]  # is_mixed=0!

    bundle = tmp_path / "split_mode.pkl"
    joblib.dump(
        {
            "prefill": _ConstTagReg(0.080),
            "decode": _ConstTagReg(0.005),
            "features": list(ML_FEATURE_NAMES_V2),
        },
        bundle,
    )
    pred = MLTimePredictor(
        ModelInfo(model_path="stub", num_hidden_layers=36, hidden_size=4096),
        AcceleratorInfo(
            name="stub_hw", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
        ),
        SchedulerConfig(server_info=SimpleNamespace(pp_size=1)),
        database_path=str(bundle),
        prefill_scale_factor=1.5,
        decode_scale_factor=2.0,
    )
    assert pred.predict_infer_time(sb_ext) == pytest.approx(0.080 * 1.5)


def test_replay_stage_metrics_not_shadowed_and_aggregated_across_pp(tmp_path):
    from sglang_simulator.simulation.sglang.scheduler import (
        _aggregate_stage_predictor_metrics,
    )

    hit_key = json.dumps([[16, 0]])
    s0_path = tmp_path / "s0.json"
    s1_path = tmp_path / "s1.json"
    full_path = tmp_path / "full.json"
    s0_path.write_text(json.dumps({hit_key: 0.010}), encoding="utf-8")
    # Stage 1 table intentionally omits hit_key to trigger a miss on PP1 only!
    s1_path.write_text(json.dumps({json.dumps([[999, 0]]): 0.020}), encoding="utf-8")
    full_path.write_text(json.dumps({hit_key: 0.030}), encoding="utf-8")

    model = ModelInfo(model_path="stub", num_hidden_layers=36, hidden_size=4096)
    hw = AcceleratorInfo(
        name="stub_hw", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
    )
    cfg = SchedulerConfig(server_info=SimpleNamespace(pp_size=2))

    # Even when database_path is ALSO provided, get_metrics() must not shadow stage counts.
    staged = ReplayTimePredictor(
        model,
        hw,
        cfg,
        database_path=str(full_path),
        stage_database_paths=[str(s0_path), str(s1_path)],
        miss_strategy="zero",
    )
    clock0 = ForwardClock(staged, SimulationMode.OFFLINE, pp_rank=0, pp_size=2)
    clock1 = ForwardClock(staged, SimulationMode.OFFLINE, pp_rank=1, pp_size=2)

    batch = _fake_forward_batch([16], [0])
    t0 = clock0.launch(batch)
    t1 = clock1.launch(batch, upstream_pp=t0.to_pp_payload())
    reconstructed = ForwardTiming.from_pp_payload(
        t1.to_pp_payload(), mode=SimulationMode.OFFLINE
    )

    # Predictor-level metrics include both stages (1 hit on PP0 + 1 miss on PP1).
    local_metrics = staged.get_metrics()
    assert local_metrics["replay_exact_match_steps"] == 1
    assert local_metrics["replay_miss_steps"] == 1
    assert local_metrics["replay_fallback_rate"] == pytest.approx(0.5)

    # Cross-rank PP payload metrics carry both stages to PP0 for aggregation.
    agg = _aggregate_stage_predictor_metrics(reconstructed.stage_predictor_metrics)
    assert agg["replay_exact_match_steps"] == 1
    assert agg["replay_miss_steps"] == 1
    assert agg["replay_zero_fallback_steps"] == 1
    assert agg["replay_fallback_rate"] == pytest.approx(0.5)
    assert len(agg["replay_stage_metrics"]) == 2
    assert agg["replay_stage_metrics"][0]["replay_exact_match_steps"] == 1
    assert agg["replay_stage_metrics"][1]["replay_miss_steps"] == 1


def test_forward_clock_blocking_overlaps_predictor_overhead(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    class _SlowPredictor(_StubPredictor):
        def predict_stage_time(self, batch, *, pp_rank, pp_size):
            now[0] += 0.004  # Simulate 4ms sklearn.predict CPU overhead
            return super().predict_stage_time(batch, pp_rank=pp_rank, pp_size=pp_size)

    clock = ForwardClock(
        _SlowPredictor([0.016]), SimulationMode.BLOCKING, pp_rank=0, pp_size=1
    )
    timing = clock.launch(_fake_forward_batch([16], [0]))
    # ready_at must anchor at launch entry (100.0 + 0.016), not 100.004 + 0.016.
    assert timing.ready_at == pytest.approx(100.016)


def test_replay_predictor_single_and_per_stage_tables(tmp_path):
    key = json.dumps([[16, 0]])
    full_path = tmp_path / "full.json"
    full_path.write_text(json.dumps({key: 0.040}), encoding="utf-8")

    s0_path = tmp_path / "stage0.json"
    s1_path = tmp_path / "stage1.json"
    s0_path.write_text(json.dumps({key: 0.012}), encoding="utf-8")
    s1_path.write_text(json.dumps({key: 0.028}), encoding="utf-8")

    model = ModelInfo(model_path="stub", num_hidden_layers=36, hidden_size=4096)
    hw = AcceleratorInfo(
        name="stub_hw", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
    )
    cfg = SchedulerConfig(server_info=SimpleNamespace(pp_size=2))
    batch = ScheduleBatch([ScheduleRequest(16, 0)])

    # Single table splits proportionally by layer share
    single = ReplayTimePredictor(
        model, hw, cfg, database_path=str(full_path), pp_comm_ms=1.5
    )
    assert single.predict_stage_time(batch, pp_rank=0, pp_size=2) == pytest.approx(
        0.020
    )
    assert single.predict_stage_time(batch, pp_rank=1, pp_size=2) == pytest.approx(
        0.020
    )
    assert single.predict_pp_comm_time(batch, 0, 1, pp_size=2) == pytest.approx(0.0015)

    # Per-stage tables predict directly per stage without dividing
    staged = ReplayTimePredictor(
        model,
        hw,
        cfg,
        stage_database_paths=[str(s0_path), str(s1_path)],
        pp_comm_ms=2.0,
    )
    assert staged.predict_stage_time(batch, pp_rank=0, pp_size=2) == pytest.approx(
        0.012
    )
    assert staged.predict_stage_time(batch, pp_rank=1, pp_size=2) == pytest.approx(
        0.028
    )
    assert staged.predict_pp_comm_time(batch, 0, 1, pp_size=2) == pytest.approx(0.002)


def test_aisimulate_pp_stage_and_p2p_conservation(monkeypatch):
    # Verify compute + (pp_size - 1) * hop_p2p == predict_infer_time without
    # requiring the optional aisimulate SDK to be installed.
    import types

    for mod_name in (
        "aisimulate",
        "aisimulate.sdk",
        "aisimulate.sdk.backends",
        "aisimulate.sdk.backends.factory",
        "aisimulate.sdk.common",
        "aisimulate.sdk.config",
        "aisimulate.sdk.inference_session",
        "aisimulate.sdk.perf_database",
    ):
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))

    sys.modules["aisimulate.sdk"].models = types.SimpleNamespace(BaseModel=object)
    sys.modules["aisimulate.sdk.backends.factory"].get_backend = lambda *_a, **_kw: None

    class _EnumStub:
        bfloat16 = "bf16"
        fp8_block = "fp8_block"
        int8_wo = "int8_wo"
        nvfp4 = "nvfp4"
        int4_wo = "int4_wo"
        fp8 = "fp8"
        half = "half"
        int8 = "int8"
        SILICON = "SILICON"
        HYBRID = "HYBRID"
        EMPIRICAL = "EMPIRICAL"
        SOL = "SOL"
        SOL_FULL = "SOL_FULL"

    for name in (
        "CommQuantMode",
        "DatabaseMode",
        "FMHAQuantMode",
        "GEMMQuantMode",
        "KVCacheQuantMode",
        "MoEQuantMode",
    ):
        setattr(sys.modules["aisimulate.sdk.common"], name, _EnumStub)
    sys.modules["aisimulate.sdk.config"].ModelConfig = object
    sys.modules["aisimulate.sdk.config"].RuntimeConfig = object
    sys.modules["aisimulate.sdk.inference_session"].InferenceSession = object
    sys.modules["aisimulate.sdk.perf_database"].get_database = lambda *_a, **_kw: None
    sys.modules["aisimulate.sdk.perf_database"].get_systems_paths = lambda: []

    from sglang_simulator.time_predictor.aisimulate import AISimulateTimePredictor

    pred = object.__new__(AISimulateTimePredictor)
    InferTimePredictor.__init__(
        pred,
        ModelInfo(model_path="stub", num_hidden_layers=94, hidden_size=4096),
        AcceleratorInfo(
            name="stub_hw", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
        ),
        SchedulerConfig(server_info=SimpleNamespace(pp_size=4)),
    )
    pred.prefill_scale_factor = 1.2
    pred.decode_scale_factor = 1.0
    pred.prefill_min_latency = 0.0
    pred._is_oom = False
    pred.predict_infer_latency_dict = lambda _batch: {
        "context_attention": 60.0,
        "context_mlp": 40.0,
        "context_p2p": 9.0,  # 3 hops * 3.0 ms
    }

    batch = ScheduleBatch([ScheduleRequest(128, 0)])
    full_s = pred.predict_infer_time(batch)
    stages_s = [pred.predict_stage_time(batch, pp_rank=r, pp_size=4) for r in range(4)]
    comm_s = pred.predict_pp_comm_time(batch, 0, 1, pp_size=4)
    assert comm_s == pytest.approx((9.0 * 1.2) / 3 / 1e3)
    assert sum(stages_s) + 3 * comm_s == pytest.approx(full_s)


def test_parallel_folds_intra_stage_tp_for_single_and_cross_node_pp():
    from sglang.srt.server_args import ServerArgs

    base_kwargs = dict(
        model_path=str(ASSETS / "qwen3-8b"),
        tokenizer_path=str(EXAMPLES / "assets" / "tokenizer"),
        load_format="dummy",
        device="cpu",
        attention_backend="torch_native",
        sampling_backend="pytorch",
        disable_prefill_cuda_graph=True,
        disable_decode_cuda_graph=True,
        disable_overlap_schedule=True,
    )

    # Single-node PP2 x TP2 -> fold TP to 1, keep PP=2
    folded = simulation_server_args(
        ServerArgs(**base_kwargs, pp_size=2, tp_size=2, ep_size=1)
    )
    assert folded.pp_size == 2
    assert folded.tp_size == 1
    assert folded._simulator_parallel.tp_size == 2
    assert folded._simulator_parallel.ep_size == 1
    assert folded._simulator_parallel.pp_size == 2

    # Cross-node PP2 x intra-node TP4 (nnodes=2, pp_size % nnodes == 0) -> fold TP to 1
    cross_node = simulation_server_args(
        ServerArgs(
            **base_kwargs,
            nnodes=2,
            node_rank=0,
            dist_init_addr="127.0.0.1:29500",
            pp_size=2,
            tp_size=4,
            ep_size=1,
        )
    )
    assert cross_node.pp_size == 2
    assert cross_node.nnodes == 2
    assert cross_node.tp_size == 1
    assert cross_node._simulator_parallel.tp_size == 4
    assert cross_node._simulator_parallel.ep_size == 1
    assert cross_node._simulator_parallel.pp_size == 2

    # TP spanning nodes (nnodes=4, pp_size=2, pp_size % nnodes != 0) -> unsupported
    with pytest.raises(NotImplementedError):
        simulation_server_args(
            ServerArgs(
                **base_kwargs,
                nnodes=4,
                node_rank=0,
                dist_init_addr="127.0.0.1:29501",
                pp_size=2,
                tp_size=4,
                ep_size=1,
            )
        )


class _PPServingRunner:
    def __init__(self, config_path: Path, tmp_path: Path, engine_args: tuple[str, ...]):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]

        self.output_dir = tmp_path / "output"
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES="",
            SGLANG_USE_CPU_ENGINE="1",
            SGLANG_SIMULATOR_CONFIG_PATH=str(config_path),
            SGLANG_SIMULATOR_OUTPUT_MODE="BLOCKING",
            SGLANG_SIMULATOR_OUTPUT_DIR=str(self.output_dir),
        )
        cmd = [
            sys.executable,
            "-m",
            "sglang_simulator.simulation.sglang.launch_server",
            "--model-path",
            str(ASSETS / "qwen3-8b"),
            "--sim-config-path",
            str(config_path),
            "--port",
            str(self.port),
            "--tokenizer-path",
            str(EXAMPLES / "assets" / "tokenizer"),
            "--max-total-tokens",
            "8192",
            "--max-running-requests",
            "8",
            "--disable-overlap-schedule",
            *engine_args,
            f"--admin-api-key={ADMIN_API_KEY}",
        ]
        self.server_proc = subprocess.Popen(cmd, env=env, preexec_fn=os.setsid)
        for _ in range(120):
            if self.server_proc.poll() is not None:
                raise RuntimeError("SGLang Simulator PP server exited during startup")
            try:
                if requests.get(self.base_url, timeout=1).status_code < 500:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        self.shutdown()
        raise RuntimeError("SGLang Simulator PP server did not become ready")

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def benchmark(self, output_file: Path) -> dict:
        cmd = [
            sys.executable,
            str(BENCH_SERVING),
            "--simulator-mode=blocking",
            "--backend=sglang",
            f"--base-url={self.base_url}",
            f"--model={ASSETS / 'qwen3-8b'}",
            f"--tokenizer={EXAMPLES / 'assets' / 'tokenizer'}",
            "--dataset-name=sharegpt",
            f"--dataset-path={EXAMPLES / 'workloads' / 'sharegpt-example.json'}",
            "--sharegpt-output-len=4",
            "--num-prompts=3",
            "--disable-tqdm",
            "--profile",
            f"--admin-api-key={ADMIN_API_KEY}",
            f"--output-file={output_file}",
        ]
        env = os.environ.copy()
        env["SGLANG_SIMULATOR_OUTPUT_DIR"] = str(self.output_dir)
        subprocess.run(cmd, env=env, check=True)
        assert output_file.is_file()
        return json.loads(
            (self.output_dir / "metrics.json").read_text(encoding="utf-8")
        )

    def shutdown(self):
        if self.server_proc.poll() is not None:
            return
        os.killpg(self.server_proc.pid, signal.SIGTERM)
        try:
            self.server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(self.server_proc.pid, signal.SIGKILL)
            self.server_proc.wait()


def _write_pp_replay_config(
    tmp_path: Path, *, pp_size: int = 2, pp_comm_ms: float = 2.0
) -> Path:
    replay_table = tmp_path / "pp_replay.json"
    replay_table.write_text(json.dumps({}), encoding="utf-8")
    cfg = {
        "platform": {
            "accelerator": {"name": "h20_sxm"},
            "disk_read_bandwidth_gb": 8,
            "disk_write_bandwidth_gb": 8,
            "memory_read_bandwidth_gb": 64,
            "memory_write_bandwidth_gb": 64,
            "num_device_per_node": 1,
        },
        "predictor": {
            "name": "replay",
            "database_path": str(replay_table),
            "miss_strategy": "zero",
            "miss_fallback_seconds": 0.04,
            "pp_comm_ms": pp_comm_ms,
        },
        "scheduler": {
            "data_type": "BF16",
            "kv_cache_data_type": "BF16",
            "backend_name": "sglang",
        },
    }
    cfg_path = tmp_path / "pp_sim_config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return cfg_path


@pytest.mark.parametrize(
    "engine_args",
    [
        ("--pp-size", "2"),
        ("--pp-size", "2", "--tp-size", "2"),
    ],
)
def test_pp2_serving_blocking(engine_args, tmp_path):
    cfg_path = _write_pp_replay_config(tmp_path, pp_size=2, pp_comm_ms=2.0)
    runner = _PPServingRunner(cfg_path, tmp_path, engine_args=engine_args)
    try:
        metrics = runner.benchmark(tmp_path / "benchmark.json")
    finally:
        runner.shutdown()

    assert metrics["completed"] == 3
    assert metrics["total_output"] == 12
    assert metrics["mean_ttft_ms"] >= 35.0
    assert metrics["mean_tpot_ms"] > 0
    assert metrics["mean_itl_ms"] > 0
    assert metrics["input_throughput"] > 0

    iter_rows = [
        json.loads(line)
        for line in (runner.output_dir / "iteration.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert iter_rows
    assert all(len(row.get("stage_latencies", ())) == 2 for row in iter_rows)
    assert all(
        row.get("pp_comm_latency", 0.0) == pytest.approx(0.002) for row in iter_rows
    )


def test_meta_factories_excludes_simulated_host_storage_from_storage_bytes():
    import torch

    from sglang_simulator.simulation.sglang.meta_layout import (
        MetaFactories,
        storage_bytes,
    )

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            with torch.device("meta"), MetaFactories():
                # Simulated GPU weight (1024 * 2B = 2048B)
                self.gpu_weight = torch.nn.Parameter(
                    torch.empty((32, 32), dtype=torch.bfloat16, device="cuda"),
                    requires_grad=False,
                )
                # Simulated offloaded host table (pinned PLE path)
                self.host_table = torch.nn.Parameter(
                    torch.empty(
                        (1024, 1024),
                        dtype=torch.float8_e4m3fn,
                        device="cpu",
                        pin_memory=True,
                    ),
                    requires_grad=False,
                )

    model = _DummyModel()
    assert model.gpu_weight.is_meta
    assert model.host_table.is_meta
    assert getattr(
        model.host_table.untyped_storage(), "_simulated_host_storage", False
    )
    assert storage_bytes(model) == 32 * 32 * 2


class _ConstRegressor:
    def __init__(self, value: float):
        self.value = value

    def predict(self, rows):
        return [self.value for _ in rows]


def test_ml_predictor_per_stage_models_and_threadpool(tmp_path):
    import joblib

    from sglang_simulator.time_predictor.ml import MLTimePredictor
    from sglang_simulator.time_predictor.ml_features import ML_FEATURE_NAMES

    p0 = tmp_path / "pp0.pkl"
    p1 = tmp_path / "pp1.pkl"
    joblib.dump(
        {"model": _ConstRegressor(0.012), "features": list(ML_FEATURE_NAMES)}, p0
    )
    joblib.dump(
        {"model": _ConstRegressor(0.018), "features": list(ML_FEATURE_NAMES)}, p1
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
        pp_comm_ms=7.0,
    )
    batch = ScheduleBatch([ScheduleRequest(16384, 0)])
    assert pred.predict_stage_time(batch, pp_rank=0, pp_size=2) == pytest.approx(0.012)
    assert pred.predict_stage_time(batch, pp_rank=1, pp_size=2) == pytest.approx(0.018)
    assert pred.predict_pp_comm_time(batch, 0, 1, pp_size=2) == pytest.approx(0.007)


def test_group_coordinator_hook_repairs_tensor_metadata_module(monkeypatch):
    import collections
    import pickle
    import types

    from sglang_simulator.simulation.sglang.parallel import C_GroupCoordinatorHook

    fake_mod_name = C_GroupCoordinatorHook.HOOK_MODULE_NAME
    broken_meta = collections.namedtuple("TensorMetadata", ["device", "dtype", "size"])
    broken_meta.__module__ = "collections"

    class _DummyCoordinator:
        def __init__(self, *args, **kwargs):
            pass

    fake_mod = types.ModuleType(fake_mod_name)
    fake_mod.TensorMetadata = broken_meta
    fake_mod.GroupCoordinator = _DummyCoordinator
    monkeypatch.setitem(sys.modules, fake_mod_name, fake_mod)

    C_GroupCoordinatorHook.hook(_DummyCoordinator)
    assert broken_meta.__module__ == fake_mod_name
    # Pickling succeeds once __module__ points to the real module.
    data = pickle.dumps(broken_meta("cpu", "fp16", (2, 4)))
    assert pickle.loads(data) == broken_meta("cpu", "fp16", (2, 4))

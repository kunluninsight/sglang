"""Unit tests for L2 HiCache load-back overhead, pipelining, and physical hooks."""


import numpy as np
import pytest
import torch
from sglang_simulator.simulation.manager import ConfigManager, StateManager
from sglang_simulator.simulation.sglang.forward_timing import (
    compute_pipelined_step_timing,
)
from sglang_simulator.simulation.sglang.mem_pool_host import (
    _effective_transfer_chunks,
    _install_transport_methods,
    _sim_backup_from_device_all_layer,
    _sim_load_to_device_per_layer,
)
from sglang_simulator.simulation.types import PlatformConfig


@pytest.fixture(autouse=True)
def _reset_state_and_platform(monkeypatch):
    StateManager.reset()
    platform = PlatformConfig(
        device="a100_sxm",
        memory_read_bandwidth_gb=32.0,
        memory_write_bandwidth_gb=32.0,
    )
    monkeypatch.setattr(ConfigManager, "get_platform_config", classmethod(lambda cls: platform))
    monkeypatch.setattr(ConfigManager, "get_scheduler_config", classmethod(lambda cls: None))
    yield
    StateManager.reset()


class _FakeHostPool:
    def __init__(self, layer_num: int = 28, size_per_token: int = 57344):
        self.layer_num = layer_num
        self._size_per_token = size_per_token
        self.dtype = torch.bfloat16

    def get_size_per_token(self) -> float:
        return float(self._size_per_token)


def test_effective_transfer_chunks_kernel_vs_direct():
    # 100 fragmented 64 KB segments
    segments = np.full(100, 65536.0, dtype=np.float64)
    kernel_chunks = _effective_transfer_chunks(segments, "kernel")
    direct_chunks = _effective_transfer_chunks(segments, "direct")

    assert len(kernel_chunks) == 1
    assert kernel_chunks[0] == pytest.approx(float(np.sum(segments)))
    assert len(direct_chunks) == 100
    assert np.array_equal(direct_chunks, segments)


def test_fragmented_kernel_load_does_not_multiply_launch_overhead():
    pool = _FakeHostPool(layer_num=28, size_per_token=57344)
    # 200 non-contiguous token indices (every 2nd index)
    host_idx = torch.arange(0, 400, 2, dtype=torch.int64)
    dev_idx = torch.arange(0, 400, 2, dtype=torch.int64)

    for layer_id in range(28):
        _sim_load_to_device_per_layer(
            pool, None, host_idx, dev_idx, layer_id, "kernel"
        )
    kernel_dur, kernel_layers = StateManager.pop_hicache_l2_load_dur_and_layers()
    kernel_stats = StateManager.pop_hicache_l2_load_stats()

    assert kernel_layers == 28
    assert kernel_stats["h2d_load_call_count"] == 28
    assert kernel_stats["h2d_load_segment_count"] == 28 * 200

    for layer_id in range(28):
        _sim_load_to_device_per_layer(
            pool, None, host_idx, dev_idx, layer_id, "direct"
        )
    direct_dur, direct_layers = StateManager.pop_hicache_l2_load_dur_and_layers()

    assert direct_layers == 28
    # Direct charges 6.67 us per segment per layer; kernel charges once per layer.
    extra_overhead = direct_dur - kernel_dur
    expected_extra = 28 * (200 - 1) * 6.67e-6
    assert extra_overhead == pytest.approx(expected_extra, rel=1e-4)
    assert direct_dur > kernel_dur * 5.0


def test_install_transport_methods_hooks_physical_overrides():
    class _BasePool:
        def __init__(self):
            pass

        def load_to_device_per_layer(self, *args, **kwargs):
            raise AssertionError("should be hooked")

        def load_to_device_per_layer_physical(self, *args, **kwargs):
            return self.load_to_device_per_layer(*args, **kwargs)

        def backup_from_device_all_layer(self, *args, **kwargs):
            raise AssertionError("should be hooked")

        def backup_from_device_all_layer_physical(self, *args, **kwargs):
            return self.backup_from_device_all_layer(*args, **kwargs)

    class _OverridingUnifiedPool(_BasePool):
        def load_to_device_per_layer_physical(self, *args, **kwargs):
            raise AssertionError("must not bypass simulator hook")

        def backup_from_device_all_layer_physical(self, *args, **kwargs):
            raise AssertionError("must not bypass simulator hook")

    class _DelegatingPool(_BasePool):
        pass

    _install_transport_methods(_OverridingUnifiedPool)
    _install_transport_methods(_DelegatingPool)

    assert _OverridingUnifiedPool.load_to_device_per_layer_physical is _sim_load_to_device_per_layer
    assert _OverridingUnifiedPool.backup_from_device_all_layer_physical is _sim_backup_from_device_all_layer
    # Delegating subclass inherits _BasePool.*_physical without redundant override.
    assert "load_to_device_per_layer_physical" not in _DelegatingPool.__dict__


def test_unified_envelope_pool_transfers_once_at_layer_zero():
    class _FakeUnifiedEnvelopePool:
        def __init__(self):
            self.slot_page_size = 64
            self._shared_backing = object()
            self.item_bytes = 64 * 57344
            self.layer_num = 1
            self.page_aligned_only = True

        def _has_transfer_indices(self, h, d):
            return len(h) > 0

        def _to_page_indices(self, idx):
            return idx[:: self.slot_page_size] // self.slot_page_size

    pool = _FakeUnifiedEnvelopePool()
    host_idx = torch.arange(0, 128, dtype=torch.int64)
    dev_idx = torch.arange(0, 128, dtype=torch.int64)

    for layer_id in range(28):
        _sim_load_to_device_per_layer(
            pool, None, host_idx, dev_idx, layer_id, "kernel"
        )
    dur, layers = StateManager.pop_hicache_l2_load_dur_and_layers()
    stats = StateManager.pop_hicache_l2_load_stats()

    assert dur > 0
    assert layers == 1
    assert stats["h2d_load_call_count"] == 1
    assert stats["h2d_load_bytes"] == pytest.approx(2 * 64 * 57344)


def test_pipelined_step_timing_compute_bound_h2d_bound_and_single_layer():
    # Compute-bound layer-wise overlap (L=28): visible stall = load / L
    ready, vis = compute_pipelined_step_timing(
        now=10.0,
        prev_ready_at=0.0,
        upstream_ready_at=0.0,
        stage_duration=0.020,
        load_duration=0.007,
        load_layers=28,
    )
    assert ready == pytest.approx(10.0 + 0.020 + 0.007 / 28)
    assert vis == pytest.approx(0.007 / 28)

    # H2D-bound layer-wise overlap (L=28): ready = now + load + fwd / L
    ready, vis = compute_pipelined_step_timing(
        now=10.0,
        prev_ready_at=0.0,
        upstream_ready_at=0.0,
        stage_duration=0.015,
        load_duration=0.022,
        load_layers=28,
    )
    assert ready == pytest.approx(10.0 + 0.022 + 0.015 / 28)
    assert vis == pytest.approx(0.022 + 0.015 / 28 - 0.015)

    # Single-shot all-layer transfer (load_layers=1): fully serialized
    ready, vis = compute_pipelined_step_timing(
        now=10.0,
        prev_ready_at=0.0,
        upstream_ready_at=0.0,
        stage_duration=0.020,
        load_duration=0.007,
        load_layers=1,
    )
    assert ready == pytest.approx(10.0 + 0.027)
    assert vis == pytest.approx(0.007)

    # Fully hidden behind prior in-flight forward
    ready, vis = compute_pipelined_step_timing(
        now=10.0,
        prev_ready_at=10.030,
        upstream_ready_at=0.0,
        stage_duration=0.020,
        load_duration=0.010,
        load_layers=28,
    )
    assert ready == pytest.approx(10.050)
    assert vis == pytest.approx(0.0)

    # PP stage r > 0 waiting on upstream activations + P2P hop
    ready, vis = compute_pipelined_step_timing(
        now=10.0,
        prev_ready_at=10.005,
        upstream_ready_at=10.025,
        stage_duration=0.010,
        load_duration=0.015,
        load_layers=14,
    )
    assert ready == pytest.approx(10.035)
    assert vis == pytest.approx(0.0)

    # Zero load leaves timing untouched
    ready, vis = compute_pipelined_step_timing(
        now=10.0,
        prev_ready_at=10.005,
        upstream_ready_at=0.0,
        stage_duration=0.012,
        load_duration=0.0,
        load_layers=1,
    )
    assert ready == pytest.approx(10.017)
    assert vis == pytest.approx(0.0)

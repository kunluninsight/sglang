"""Unit tests for scheduler/cache release-compatibility simulator hooks."""

import json
from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.prefill_load import (
    waiting_for_prefill_excluding_bootstrap,
)
from sglang_simulator.simulation.sglang.unified_radix_cache import (
    C_UnifiedRadixCacheHook,
)
from sglang_simulator.simulation.types import SchedulerConfig


@pytest.fixture(autouse=True)
def _reset_config():
    ConfigManager.reset_config_cache()
    yield
    ConfigManager.reset_config_cache()


def _write_config(tmp_path, monkeypatch, scheduler_cfg: dict):
    cfg_path = tmp_path / "sim_config.json"
    cfg_path.write_text(json.dumps({"scheduler": scheduler_cfg}))
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    ConfigManager.reset_config_cache()


def test_config_manager_compat_defaults_and_overrides(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, {})
    assert ConfigManager.mamba_path_cap_counts_host() is None
    assert ConfigManager.queue_write_through_backups() is None
    assert ConfigManager.prefill_load_exclude_bootstrap() is False

    _write_config(
        tmp_path,
        monkeypatch,
        {
            "mamba_path_cap_counts_host": False,
            "queue_write_through_backups": False,
            "prefill_load_exclude_bootstrap": True,
        },
    )
    assert ConfigManager.mamba_path_cap_counts_host() is False
    assert ConfigManager.queue_write_through_backups() is False
    assert ConfigManager.prefill_load_exclude_bootstrap() is True

    sched = SchedulerConfig()
    ConfigManager.set_scheduler_config(sched)
    assert sched.mamba_path_cap_counts_host is False
    assert sched.queue_write_through_backups is False
    assert sched.prefill_load_exclude_bootstrap is True


def test_config_manager_rejects_invalid_compat_types(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, {"mamba_path_cap_counts_host": "false"})
    with pytest.raises(ValueError, match="mamba_path_cap_counts_host"):
        ConfigManager.mamba_path_cap_counts_host()

    _write_config(tmp_path, monkeypatch, {"queue_write_through_backups": "false"})
    with pytest.raises(ValueError, match="queue_write_through_backups"):
        ConfigManager.queue_write_through_backups()

    _write_config(tmp_path, monkeypatch, {"prefill_load_exclude_bootstrap": 1})
    with pytest.raises(ValueError, match="prefill_load_exclude_bootstrap"):
        ConfigManager.prefill_load_exclude_bootstrap()


def test_unified_radix_cache_hook_mamba_path_cap_override(tmp_path, monkeypatch):
    class FakeUnifiedRadixCache:
        def __init__(self):
            self.cache_controller = None
            self.called = 0

        def check_hicache_events(self):
            return "ok"

        def _init_mamba_path_cap_counts_host(self):
            self.called += 1

    C_UnifiedRadixCacheHook.hook(FakeUnifiedRadixCache)

    # Default (None): native method executes.
    _write_config(tmp_path, monkeypatch, {})
    cache_default = FakeUnifiedRadixCache()
    cache_default._init_mamba_path_cap_counts_host()
    assert cache_default.called == 1

    # Explicit True: native method executes.
    _write_config(tmp_path, monkeypatch, {"mamba_path_cap_counts_host": True})
    cache_true = FakeUnifiedRadixCache()
    cache_true._init_mamba_path_cap_counts_host()
    assert cache_true.called == 1

    # Explicit False: native method is skipped.
    _write_config(tmp_path, monkeypatch, {"mamba_path_cap_counts_host": False})
    cache_false = FakeUnifiedRadixCache()
    cache_false._init_mamba_path_cap_counts_host()
    assert cache_false.called == 0


def test_unified_radix_cache_hook_handles_missing_mamba_cap_method():
    class OlderUnifiedRadixCache:
        def __init__(self):
            self.cache_controller = None

        def check_hicache_events(self):
            return "ok"

    C_UnifiedRadixCacheHook.hook(OlderUnifiedRadixCache)
    cache = OlderUnifiedRadixCache()
    assert cache.check_hicache_events() == "ok"
    assert not hasattr(cache, "_init_mamba_path_cap_counts_host")


def test_waiting_for_prefill_excluding_bootstrap():
    req_a = SimpleNamespace(
        seqlen=4096, num_matched_prefix_tokens=1024, cache_request_handle="a"
    )
    req_b = SimpleNamespace(
        seqlen=2048, num_matched_prefix_tokens=512, cache_request_handle="b"
    )
    chunk = SimpleNamespace(seqlen=8192, prefix_len=6144)

    probe_matched = SimpleNamespace(
        waiting_queue_prefix_matched=lambda: True,
        get_recent_cache_hit_rate=lambda: 0.5,
        get_waiting_queue=lambda: [req_a, req_b],
        get_waiting_storage_span=lambda h: (1024, 2048) if h == "a" else None,
        get_chunked_req=lambda: chunk,
        # Bootstrap queue present on probe should be ignored by this helper.
        get_bootstrap_queue=lambda: [SimpleNamespace(seqlen=16384)],
    )
    # req_a: (4096 - 1024) - (2048 - 1024) = 2048
    # req_b: 2048 - 512 = 1536
    # chunk: 8192 - 6144 = 2048
    assert waiting_for_prefill_excluding_bootstrap(probe_matched) == 2048 + 1536 + 2048

    probe_unmatched = SimpleNamespace(
        waiting_queue_prefix_matched=lambda: False,
        get_recent_cache_hit_rate=lambda: 0.25,
        get_waiting_queue=lambda: [req_a],
        get_waiting_storage_span=None,
        get_chunked_req=lambda: None,
    )
    assert waiting_for_prefill_excluding_bootstrap(probe_unmatched) == int(4096 * 0.75)


def test_unified_radix_cache_hook_queue_write_through_override(tmp_path, monkeypatch):
    class FakeUnifiedRadixCache:
        def __init__(self):
            self.cache_controller = None
            self.queued = []
            self.immediate = []

        def check_hicache_events(self):
            return "ok"

        def _queue_write_through_backup(self, action):
            self.queued.append(action)

        def _execute_and_commit_kv_backup(self, action):
            self.immediate.append(action)

    C_UnifiedRadixCacheHook.hook(FakeUnifiedRadixCache)

    # Default (None): native queued write-through runs.
    _write_config(tmp_path, monkeypatch, {})
    cache_default = FakeUnifiedRadixCache()
    cache_default._queue_write_through_backup("act-default")
    assert cache_default.queued == ["act-default"]
    assert cache_default.immediate == []

    # Explicit True: native queued write-through runs.
    _write_config(tmp_path, monkeypatch, {"queue_write_through_backups": True})
    cache_true = FakeUnifiedRadixCache()
    cache_true._queue_write_through_backup("act-true")
    assert cache_true.queued == ["act-true"]
    assert cache_true.immediate == []

    # Explicit False: immediate backup runs at insert time.
    _write_config(tmp_path, monkeypatch, {"queue_write_through_backups": False})
    cache_false = FakeUnifiedRadixCache()
    cache_false._queue_write_through_backup("act-false-1")
    cache_false._queue_write_through_backup("act-false-2")
    assert cache_false.queued == []
    assert cache_false.immediate == ["act-false-1", "act-false-2"]


def test_unified_radix_cache_hook_skips_write_through_when_method_missing():
    class OlderUnifiedRadixCache:
        def __init__(self):
            self.cache_controller = None

        def check_hicache_events(self):
            return "ok"

    C_UnifiedRadixCacheHook.hook(OlderUnifiedRadixCache)
    cache = OlderUnifiedRadixCache()
    assert not hasattr(cache, "_queue_write_through_backup")

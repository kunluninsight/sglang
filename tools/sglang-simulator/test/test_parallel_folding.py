"""Focused unit tests for CP/DCP/DP folding and attention-DP tp_rank layout."""

import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.hook_bootstrap import (
    install_simulator_runtime_hooks,
)
from sglang_simulator.simulation.sglang.parallel import (
    model_parallel_layout,
    simulation_server_args,
)


def _base_server_kwargs() -> dict:
    assets = Path(__file__).parent / "assets"
    examples = Path(__file__).parent.parent / "examples"
    model_dir = next(p for p in sorted(assets.iterdir()) if p.is_dir())
    return dict(
        model_path=str(model_dir),
        tokenizer_path=str(examples / "assets" / "tokenizer"),
        load_format="dummy",
        device="cpu",
        attention_backend="torch_native",
        sampling_backend="pytorch",
        disable_prefill_cuda_graph=True,
        disable_decode_cuda_graph=True,
        disable_overlap_schedule=True,
    )


@pytest.mark.parametrize("strategy", ["zigzag", "interleave"])
def test_parallel_folds_cp_dcp_and_attn_dp(monkeypatch, strategy):
    install_simulator_runtime_hooks()
    from sglang.srt.server_args import ServerArgs

    monkeypatch.setattr(ConfigManager, "_raw_config", {})
    if sys.platform == "darwin":
        monkeypatch.setattr(
            "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
            lambda _device: 80 * 1024,
        )
    base = _base_server_kwargs()

    # Prefill CP=8 with TP=8 folds to 1 CPU process and clears CP flags.
    cp8 = simulation_server_args(
        ServerArgs(
            **base,
            tp_size=8,
            attn_cp_size=8,
            enable_prefill_cp=True,
            cp_strategy=strategy,
        )
    )
    assert cp8.tp_size == 1
    assert cp8.attn_cp_size == 1
    assert cp8.enable_prefill_cp is False
    assert cp8.cp_strategy is None
    assert cp8._simulator_parallel.tp_size == 8
    assert cp8._simulator_parallel.attn_cp_size == 8
    assert cp8._simulator_parallel.enable_prefill_cp is True
    cp8.resolve_once()

    # attn_cp=4 with TP=8 folds cleanly and preserves attn_cp_size on topology.
    cp4 = simulation_server_args(
        ServerArgs(
            **base,
            tp_size=8,
            attn_cp_size=4,
            enable_prefill_cp=True,
            cp_strategy=strategy,
        )
    )
    assert cp4.tp_size == 1
    assert cp4.attn_cp_size == 1
    assert cp4._simulator_parallel.tp_size == 8
    assert cp4._simulator_parallel.attn_cp_size == 4
    cp4.resolve_once()

    # Decode CP (dcp_size=4) folds cleanly and clears dcp_comm_backend.
    dcp4 = simulation_server_args(
        ServerArgs(
            **base,
            tp_size=8,
            dcp_size=4,
            dcp_comm_backend="a2a",
        )
    )
    assert dcp4.tp_size == 1
    assert dcp4.dcp_size == 1
    assert dcp4.dcp_comm_backend is None
    assert dcp4._simulator_parallel.tp_size == 8
    assert dcp4._simulator_parallel.dcp_size == 4
    dcp4.resolve_once()

    # Combined attn_dp=2 + attn_cp=4 with TP=8 in BLOCKING mode folds to 2 CPU
    # workers and preserves chunked_prefill_size across the second resolve_once().
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    dp_cp = simulation_server_args(
        ServerArgs(
            **base,
            tp_size=8,
            attn_dp_size=2,
            attn_cp_size=4,
            enable_prefill_cp=True,
            cp_strategy=strategy,
            chunked_prefill_size=8192,
        )
    )
    assert dp_cp.tp_size == 2
    assert dp_cp.attn_dp_size == 2
    assert dp_cp.attn_cp_size == 1
    assert dp_cp.enable_prefill_cp is False
    assert dp_cp._simulator_parallel.tp_size == 8
    assert dp_cp._simulator_parallel.attn_dp_size == 2
    assert dp_cp._simulator_parallel.attn_cp_size == 4
    dp_cp.resolve_once()
    assert dp_cp.resolved_dict()["chunked_prefill_size"] == 4096


def test_model_parallel_layout_sets_attn_tp_and_cp_groups():
    class _FakeGroup:
        def __init__(self, width: int = 1):
            self.world_size = width
            self.ranks = list(range(width))

    class _FakeParallel:
        def __init__(self, attn_dp_rank: int = 0):
            self.pp_rank = 0
            self.moe_ep_rank = 0
            self.moe_tp_rank = attn_dp_rank
            self.tp_size = 1
            self.tp_rank = attn_dp_rank
            self.ep_size = 1
            self.moe_ep_size = 1
            self.attn_tp_size = 1
            self.attn_tp_rank = 0
            self.attn_dp_size = 1
            self.attn_dp_rank = attn_dp_rank
            self.attn_cp_size = 1
            self.attn_cp_rank = 0
            self.enable_cp_tp_group_sharing = False
            self.moe_tp_size = 1
            self.tp_group = _FakeGroup(1)
            self.attn_tp_group = _FakeGroup(1)
            self.attn_cp_group = _FakeGroup(1)
            self.moe_ep_group = _FakeGroup(1)
            self.moe_tp_group = _FakeGroup(1)

        @contextmanager
        def override(self, **fields):
            saved = {k: getattr(self, k) for k in fields}
            for k, v in fields.items():
                setattr(self, k, v)
            try:
                yield
            finally:
                for k, v in saved.items():
                    setattr(self, k, v)

    fake_parallel = _FakeParallel(attn_dp_rank=1)
    server_args = SimpleNamespace(
        _simulator_parallel=SimpleNamespace(
            tp_size=8,
            ep_size=8,
            attn_dp_size=2,
            attn_cp_size=4,
            enable_cp_tp_group_sharing=False,
        )
    )
    with patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel):
        with model_parallel_layout(server_args):
            assert fake_parallel.tp_size == 8
            assert fake_parallel.tp_rank == 4
            assert fake_parallel.ep_size == 8
            assert fake_parallel.attn_dp_size == 2
            assert fake_parallel.attn_cp_size == 4
            assert fake_parallel.attn_tp_size == 1
            assert fake_parallel.attn_tp_group.world_size == 1
            assert fake_parallel.attn_cp_group.world_size == 4
            assert fake_parallel.moe_ep_group.world_size == 8
            assert (
                fake_parallel.moe_ep_rank
                == fake_parallel.moe_ep_group.rank_in_group
                == 4
            )
            assert (
                fake_parallel.moe_tp_rank
                == fake_parallel.moe_tp_group.rank_in_group
                == 0
            )
            assert fake_parallel.moe_tp_group.ranks == [4]
            assert fake_parallel.attn_cp_group.ranks == [4, 5, 6, 7]
            assert fake_parallel.tp_group.rank_in_group == 4
    assert fake_parallel.moe_ep_rank == 0 and fake_parallel.moe_tp_rank == 1
    assert fake_parallel.tp_group.ranks == [0]
    assert fake_parallel.tp_size == 1
    assert fake_parallel.tp_rank == 1
    assert fake_parallel.attn_cp_size == 1

    # DP=2 without CP (TP=8, attn_dp=2, attn_tp=4): rank 1 must remap tp_rank to 4.
    dp2_rank1 = _FakeParallel(attn_dp_rank=1)
    dp2_args = SimpleNamespace(
        _simulator_parallel=SimpleNamespace(
            tp_size=8,
            ep_size=8,
            attn_dp_size=2,
            attn_cp_size=1,
            enable_cp_tp_group_sharing=False,
        )
    )
    with patch("sglang.srt.runtime_context.get_parallel", return_value=dp2_rank1):
        with model_parallel_layout(dp2_args):
            assert dp2_rank1.tp_size == 8
            assert dp2_rank1.attn_tp_size == 4
            assert dp2_rank1.tp_rank == 4
    assert dp2_rank1.tp_rank == 1

    dp2_args._simulator_parallel.ep_size = 2
    dp2_rank1.pp_rank = 1
    with patch("sglang.srt.runtime_context.get_parallel", return_value=dp2_rank1):
        with model_parallel_layout(dp2_args):
            assert dp2_rank1.moe_ep_rank == 1
            assert dp2_rank1.moe_ep_group.ranks == [8, 12]
            assert dp2_rank1.moe_tp_group.ranks == [12, 13, 14, 15]
            assert dp2_rank1.moe_tp_group.rank_in_group == 0


@pytest.mark.parametrize(
    "nodes, tp, ep, expected", [(4, 8, 1, 8), (4, 8, 8, 8), (2, 4, 4, 2)]
)
def test_multi_host_worker_layout(monkeypatch, nodes, tp, ep, expected):
    install_simulator_runtime_hooks()
    from sglang.srt.entrypoints.engine import _calculate_rank_ranges
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.server_args import ServerArgs

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setattr(ConfigManager, "_raw_config", {})
    workers = []
    for node in range(nodes):
        args = simulation_server_args(
            ServerArgs(
                **_base_server_kwargs(),
                tp_size=tp,
                ep_size=ep,
                attn_dp_size=2,
                nnodes=nodes,
                node_rank=node,
                dist_init_addr="127.0.0.1:50123",
            )
        )
        args.resolve_once()
        args.check_server_args()
        assert args.tp_size == expected
        with get_parallel().override(nnodes=nodes, tp_size=expected, pp_size=1):
            pp_ranks, tp_ranks, _, _ = _calculate_rank_ranges(node)
        assert pp_ranks and tp_ranks
        workers.extend(tp_ranks)
    assert workers == list(range(expected))


@pytest.mark.parametrize("dp", [2, 4])
@pytest.mark.parametrize("policy", [0.3, 1.0])
def test_preserve_deployment_chunk_and_policy(monkeypatch, dp, policy):
    install_simulator_runtime_hooks()
    from sglang.srt.server_args import ServerArgs

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setattr(ConfigManager, "_raw_config", {})
    original = ServerArgs(
        **_base_server_kwargs(),
        tp_size=4,
        ep_size=4,
        attn_dp_size=dp,
        chunked_prefill_size=8192 * dp,
        schedule_conservativeness=policy,
    )
    folded = simulation_server_args(original)
    folded.resolve_once()
    assert folded.tp_size == dp
    assert folded.resolved_dict()["chunked_prefill_size"] == 8192
    assert (
        folded.resolved_dict()["schedule_conservativeness"]
        == original.resolved_dict()["schedule_conservativeness"]
    )


@pytest.mark.parametrize(
    "tp,dcp,expected",
    [
        (8, 1, 32768),
        (8, 4, 32768),
        (8, 8, 32768),
        (16, 1, 32768),
        (16, 2, 65536),
        (16, 4, 65536),
        (16, 8, 65536),
    ],
)
def test_dcp_logical_capacity(tp, dcp, expected):
    from sglang_simulator.simulation.sglang.model_runner import _folded_pool_config

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    from sglang.srt.runtime_context import get_parallel

    # Qwen3-8B: eight KV heads, 36 layers, 128-wide BF16 K and V.
    model = SimpleNamespace(is_draft_model=False, get_total_num_kv_heads=lambda: 8)
    kvc = SimpleNamespace(
        server_args=SimpleNamespace(_simulator_parallel=SimpleNamespace(dcp_size=dcp)),
        is_hybrid_swa=False,
        loc_space_scale=1,
        sparse_kv_budget_plan=None,
    )
    kvc.logical_token_capacity = KVCacheConfigurator.logical_token_capacity.__get__(kvc)
    pool = object.__new__(DefaultPoolConfigurator)
    pool._kvc = kvc
    pool._fixed_overhead_bytes = 0
    pool._fused_sparse_kv = False
    parallel = get_parallel()

    def resolve():
        heads = ModelConfig.get_num_kv_heads(model, tp, parallel.attn_dcp_size)
        pool._cell_size = heads * 36 * 128 * 2 * 2
        assert pool._cell_size == max(1, 8 * dcp // tp) * 18 * 1024
        return pool.calculate_pool_sizes(576 * 1024**2 + 3 * pool._cell_size, 16)

    with parallel.override(attn_dcp_size=1, dcp_size=1, dcp_enabled=False):
        assert _folded_pool_config(kvc, resolve).max_total_num_tokens == expected
        assert parallel.attn_dcp_size == 1 and not parallel.dcp_enabled

"""Unit tests for CorrectDraftsDistribution (flat, profiles, and 2-phase initial steps)."""

from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.draft import CorrectDraftsDistribution, draft_histogram_width


def test_flat_list_and_request_profiles_backwards_compat():
    flat = CorrectDraftsDistribution([0.0, 0.0, 1.0], seed=0)
    assert flat.enabled
    assert flat.max_correct_drafts == 2
    assert flat.sample(3) == 2
    assert flat.sample(1) == 1

    prof = CorrectDraftsDistribution(
        {"request_profiles": [[1, 0, 0], [0, 0, 1]]}, seed=0
    )
    assert prof.max_correct_drafts == 2
    r1, r2 = SimpleNamespace(), SimpleNamespace()
    draws = {prof.sample(2, r1), prof.sample(2, r2)}
    assert draws == {0, 2}
    # Subsequent draws stay pinned to the same request profile.
    assert prof.sample(2, r1) == prof.sample(2, r1)


def test_two_phase_initial_steps_transition_to_steady_state():
    dist = CorrectDraftsDistribution(
        {
            "initial_steps": 4,
            "initial_histogram": [1, 0, 0, 0],
            "histogram": [0, 0, 0, 1],
        },
        seed=7,
    )
    assert dist.max_correct_drafts == 3

    short_req = SimpleNamespace()
    assert [dist.sample(3, short_req) for _ in range(4)] == [0, 0, 0, 0]

    long_req = SimpleNamespace()
    seq = [dist.sample(3, long_req) for _ in range(10)]
    assert seq == [0, 0, 0, 0, 3, 3, 3, 3, 3, 3]


def test_two_phase_initial_steps_with_request_profiles():
    dist = CorrectDraftsDistribution(
        {
            "initial_steps": 2,
            "initial_histogram": [0, 1, 0, 0],
            "request_profiles": [[0, 0, 1, 0], [0, 0, 0, 1]],
        },
        seed=3,
    )
    r1, r2 = SimpleNamespace(), SimpleNamespace()
    assert [dist.sample(3, r1) for _ in range(2)] == [1, 1]
    assert [dist.sample(3, r2) for _ in range(2)] == [1, 1]
    steady = {dist.sample(3, r1), dist.sample(3, r2)}
    assert steady == {2, 3}


def test_two_phase_validation_errors():
    with pytest.raises(ValueError, match="unsupported keys"):
        CorrectDraftsDistribution({"histogram": [1, 1], "bogus": 1})
    with pytest.raises(ValueError, match="exactly one"):
        CorrectDraftsDistribution({"histogram": [1, 1], "request_profiles": [[1, 1]]})
    with pytest.raises(
        ValueError, match="both 'initial_steps' and 'initial_histogram'"
    ):
        CorrectDraftsDistribution({"histogram": [1, 1], "initial_steps": 5})
    with pytest.raises(ValueError, match="positive int"):
        CorrectDraftsDistribution(
            {"histogram": [1, 1], "initial_steps": True, "initial_histogram": [1, 1]}
        )
    with pytest.raises(ValueError, match="match steady width"):
        CorrectDraftsDistribution(
            {
                "histogram": [0.1, 0.2, 0.7],
                "initial_steps": 5,
                "initial_histogram": [0.5, 0.5],
            }
        )
    with pytest.raises(ValueError, match="cannot combine 'initial_histograms'"):
        CorrectDraftsDistribution(
            {
                "histogram": [1, 1],
                "initial_steps": 1,
                "initial_histogram": [1, 0],
                "initial_histograms": [[1, 0]],
            }
        )
    with pytest.raises(ValueError, match="nonempty initial_histograms"):
        CorrectDraftsDistribution({"histogram": [1, 1], "initial_histograms": []})
    with pytest.raises(ValueError, match="match steady width"):
        CorrectDraftsDistribution(
            {"histogram": [1, 1, 1], "initial_histograms": [[1, 0, 0], [1, 0]]}
        )


def test_per_step_initial_histograms_ramp_to_steady_state():
    dist = CorrectDraftsDistribution(
        {
            "initial_histograms": [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
            ],
            "histogram": [0, 0, 0, 1],
        },
        seed=11,
    )
    assert dist.max_correct_drafts == 3
    r1, r2 = SimpleNamespace(), SimpleNamespace()
    assert [dist.sample(3, r1) for _ in range(6)] == [0, 1, 2, 3, 3, 3]
    assert [dist.sample(3, r2) for _ in range(4)] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="requires a request"):
        dist.sample(3)


@pytest.mark.parametrize(
    "mode,expected",
    [("untracked", 3), ("verify", 3), ("decode", 2), ("overlap", 1)],
)
def test_reserve_correct_drafts_respects_decode_boundaries(mode, expected):
    from unittest.mock import patch

    import torch
    from sglang_simulator.simulation.sglang.sgl_kernel_hook import (
        install_load_utils_stub,
    )
    from sglang_simulator.simulation.sglang.speculative import reserve_correct_drafts

    install_load_utils_stub()

    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.decode_tracking import DecodeBoundaries, DecodeTracking
    from sglang.srt.runtime_context import get_context

    # At length five, three more tokens fit on the page. Ordinary decode
    # owns the crossing at eight, and overlap also reserves the step before it.
    req = SimpleNamespace(
        origin_input_ids=[1] * 5,
        sampling_params=SimpleNamespace(max_new_tokens=16),
        grammar=None,
        return_logprob=False,
        beam_group=None,
    )
    lengths = torch.tensor([5])
    batch = ScheduleBatch(
        reqs=[req],
        tree_cache=SimpleNamespace(page_size=8),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=8),
        req_pool_indices=torch.tensor([0]),
        seq_lens=lengths,
        seq_lens_cpu=lengths,
        device="cpu",
    )
    if mode == "verify":
        batch.decode_tracking = DecodeTracking((0,))
    elif mode in ("decode", "overlap"):
        batch.decode_tracking = DecodeTracking(
            (0,),
            DecodeBoundaries(
                mask=(False,),
                steps=(1,),
                lazy=False,
            ),
        )

    distribution = CorrectDraftsDistribution([0, 0, 0, 1])
    group = SimpleNamespace(rank_in_group=0, world_size=1)
    with (
        get_context().override_server_args(
            mamba_track_interval=8,
            _mamba_cache_chunk_size=8,
            disable_overlap_schedule=mode != "overlap",
        ),
        patch("sglang.srt.mem_cache.allocation.alloc_for_spec_decode") as allocate,
    ):
        assert reserve_correct_drafts(batch, distribution, None, group) == [expected]
        assert allocate.call_args.kwargs["num_needed_tokens"] == expected


def test_simulation_server_args_supports_dflash(monkeypatch):
    from sglang_simulator.simulation.manager import ConfigManager
    from sglang_simulator.simulation.sglang import parallel as parallel_mod

    dist = CorrectDraftsDistribution([0.05] * 7 + [0.65], seed=0)
    assert dist.max_correct_drafts == 7
    monkeypatch.setattr(
        ConfigManager,
        "get_correct_drafts_distribution",
        classmethod(lambda cls, seed=0: dist),
    )
    monkeypatch.setattr(parallel_mod, "_simulation_parallel_args", lambda args: args)

    args = SimpleNamespace(
        speculative_algorithm="DFLASH",
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=8,
        speculative_draft_model_path="/tmp/dflash",
        enable_mixed_chunk=True,
    )
    resolved = parallel_mod.simulation_server_args(args)
    assert resolved._simulator_verify_width == 8
    assert resolved.speculative_algorithm is None
    assert resolved.speculative_draft_model_path is None
    assert resolved.speculative_num_draft_tokens is None
    assert resolved.speculative_num_steps is None
    assert resolved.enable_mixed_chunk is False

    # Width smaller than histogram max_correct_drafts + 1 must fail.
    too_narrow = SimpleNamespace(
        speculative_algorithm="DFLASH",
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=4,
        speculative_draft_model_path="/tmp/dflash",
        enable_mixed_chunk=False,
    )
    with pytest.raises(ValueError, match="Speculative verify width"):
        parallel_mod.simulation_server_args(too_narrow)

    # Unsupported algorithm still fails.
    bad_algo = SimpleNamespace(
        speculative_algorithm="NGRAM",
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=8,
        speculative_draft_model_path=None,
        enable_mixed_chunk=False,
    )
    with pytest.raises(ValueError, match="NEXTN/EAGLE/DFLASH"):
        parallel_mod.simulation_server_args(bad_algo)
def test_initial_histograms_advance_only_on_sampleable_steps():
    dist = CorrectDraftsDistribution(
        {"initial_histograms": [[0, 1, 0, 0], [0, 0, 1, 0]], "histogram": [0, 0, 0, 1]},
        seed=0,
    )
    req = SimpleNamespace()
    assert [dist.sample(cap, req) for cap in (0, 3, 3, 3)] == [0, 1, 2, 3]


def test_unified_prefix_slots_and_width_helper():
    two_phase = CorrectDraftsDistribution(
        {"initial_steps": 3, "initial_histogram": [1, 0, 0, 0], "histogram": [0, 0, 0, 1]}
    )
    assert len(two_phase._prefix_slots) == 3
    assert two_phase._prefix_slots[0] is two_phase._prefix_slots[2]
    assert draft_histogram_width([1, 2, 3, 4]) == 4
    assert draft_histogram_width({"histogram": [1, 2, 3]}) == 3
    assert draft_histogram_width({"request_profiles": [[1, 2], [2, 1]]}) == 2

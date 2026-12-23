"""Unit tests for speculative decode acceptance and wall-time capture in collection hooks."""

from types import SimpleNamespace as NS

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang_simulator.tools.collect_baseline import hooks


class _SeqLens(list):
    def tolist(self):
        return list(self)


def test_collector_records_speculative_decode_acceptance_and_wall_times(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(hooks.COLLECTION_OUTPUT_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(hooks, "_rank_prefix", lambda: "TP0")
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: NS(attn_dp_enabled=False, pp_size=1),
    )
    monkeypatch.setattr(hooks, "_synchronize_device", lambda: None)

    class _Clock:
        def __init__(self):
            self.n = 0

        def time(self):
            return 1000.0

        def perf_counter(self):
            self.n += 1
            return 0.001 * self.n

    monkeypatch.setattr(hooks, "time", _Clock())

    class Scheduler:
        def run_batch(self, batch):
            return NS(accept_lens=[2, 4])

        def process_input_requests(self, recv_reqs):
            return None

        def process_batch_result(self, batch):
            batch.reqs[0].output_ids.extend([10, 11])
            batch.reqs[0].spec_verify_ct = 1
            batch.reqs[1].output_ids.extend([20, 21, 22, 23])
            batch.reqs[1].spec_verify_ct = 5

        def init_profiler(self):
            return None

    hooks.SchedulerCollectionHook.hook(Scheduler)
    state = hooks.CollectionState()
    monkeypatch.setattr(hooks, "COLLECTION_STATE", state)
    state.start()

    reqs = [
        NS(
            rid=f"d{i}",
            origin_input_ids=[1] * 8,
            cached_tokens_device=0,
            cached_tokens_host=0,
            cached_tokens_storage=0,
            output_ids=[],
            finished=lambda: False,
        )
        for i in range(2)
    ]
    batch = NS(
        forward_mode=ForwardMode.DECODE,
        reqs=reqs,
        seq_lens_cpu=_SeqLens([32, 64]),
        beam_tail=None,
    )
    sched = Scheduler()
    sched.run_batch(batch)
    sched.process_batch_result(batch)

    assert len(state.schedule_batches) == 1
    row = state.schedule_batches[0]
    assert row["accept_lens"] == [2, 4]
    assert row["committed"] == [2, 4]
    assert row["verify_ct"] == [1, 5]
    assert row["host_wall"] == 1000.0
    assert row["result_wall"] == 1000.0
def test_collector_correlates_interleaved_pp_and_same_rid_chunks(tmp_path, monkeypatch):
    monkeypatch.setenv(hooks.COLLECTION_OUTPUT_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(hooks, "_rank_prefix", lambda: "TP0")
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: NS(attn_dp_enabled=False, pp_size=2, pp_rank=0),
    )
    monkeypatch.setattr(hooks, "_synchronize_device", lambda: None)

    class _Clock:
        def __init__(self):
            self.n = 0

        def time(self):
            self.n += 1
            return 1000.0 + self.n

        def perf_counter(self):
            self.n += 1
            return 0.001 * self.n

    monkeypatch.setattr(hooks, "time", _Clock())

    class Scheduler:
        def run_batch(self, batch):
            return NS()

        def process_input_requests(self, recv_reqs):
            return None

        def process_batch_result(self, batch):
            for req in batch.reqs:
                req.output_ids.append(1)
                req.spec_verify_ct = len(req.output_ids)

        def init_profiler(self):
            return None

    hooks.SchedulerCollectionHook.hook(Scheduler)
    state = hooks.CollectionState()
    monkeypatch.setattr(hooks, "COLLECTION_STATE", state)
    state.start()

    def _mk_req(rid):
        return NS(
            rid=rid,
            origin_input_ids=[1] * 8,
            cached_tokens_device=0,
            cached_tokens_host=0,
            cached_tokens_storage=0,
            output_ids=[],
            finished=lambda: False,
        )

    def _mk_prefill(req):
        return NS(
            forward_mode=ForwardMode.EXTEND,
            reqs=[req],
            extend_lens=[8],
            prefix_lens=[0],
        )

    sched = Scheduler()
    batch_a = _mk_prefill(_mk_req("req-a"))
    batch_b = _mk_prefill(_mk_req("req-b"))
    sched.run_batch(batch_a)
    sched.run_batch(batch_b)
    sched.process_batch_result(batch_a)
    sched.process_batch_result(batch_b)

    assert state.schedule_batches[0]["request_infos"][0]["rid"] == "req-a"
    assert state.schedule_batches[0]["committed"] == [1]
    assert "result_wall" in state.schedule_batches[0]
    assert state.schedule_batches[1]["request_infos"][0]["rid"] == "req-b"
    assert state.schedule_batches[1]["committed"] == [1]
    assert state.schedule_batches[1]["result_wall"] > state.schedule_batches[0]["result_wall"]

    shared_req = _mk_req("req-same")
    chunk_1 = _mk_prefill(shared_req)
    chunk_2 = _mk_prefill(shared_req)
    sched.run_batch(chunk_1)
    sched.run_batch(chunk_2)
    sched.process_batch_result(chunk_1)
    sched.process_batch_result(chunk_2)

    assert state.schedule_batches[2]["committed"] == [1]
    assert state.schedule_batches[2]["verify_ct"] == [1]
    assert state.schedule_batches[3]["committed"] == [1]
    assert state.schedule_batches[3]["verify_ct"] == [2]
    assert state.schedule_batches[3]["result_wall"] > state.schedule_batches[2]["result_wall"]
    assert not state.pending_batches


def test_collector_correlates_batch_copy_snapshot_and_reused_batch(tmp_path, monkeypatch):
    """Overlap/PP batch.copy() snapshots correlate via forward_iter; unmatched results are counted."""
    monkeypatch.setenv(hooks.COLLECTION_OUTPUT_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(hooks, "_rank_prefix", lambda: "TP0")
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: NS(attn_dp_enabled=False, pp_size=1),
    )
    monkeypatch.setattr(hooks, "_synchronize_device", lambda: None)

    class Scheduler:
        def process_input_requests(self, recv_reqs):
            return None

        def run_batch(self, batch):
            return NS(accept_lens=[2, 4])

        def process_batch_result(self, batch):
            for req, n in zip(batch.reqs, [2, 4]):
                req.output_ids.extend([99] * n)
                req.spec_verify_ct += 1

        def init_profiler(self):
            return None

    hooks.SchedulerCollectionHook.hook(Scheduler)
    state = hooks.CollectionState()
    monkeypatch.setattr(hooks, "COLLECTION_STATE", state)
    state.start()
    sched = Scheduler()

    r1 = NS(rid="r1", origin_input_ids=[1], output_ids=[10], spec_verify_ct=0, finished=lambda: False)
    r2 = NS(rid="r2", origin_input_ids=[2], output_ids=[20], spec_verify_ct=0, finished=lambda: False)
    batch = NS(
        forward_mode=ForwardMode.DECODE,
        forward_iter=7,
        reqs=[r1, r2],
        seq_lens_cpu=_SeqLens([128, 256]),
        beam_tail=None,
    )

    try:
        # 1. Shallow snapshot (batch.copy()) with same forward_iter must correlate cleanly.
        sched.run_batch(batch)
        snapshot = NS(**vars(batch))
        snapshot.reqs = batch.reqs[:]
        sched.process_batch_result(snapshot)

        # 2. Reusing the same batch object on a new forward_iter also correlates cleanly.
        batch.forward_iter = 8
        sched.run_batch(batch)
        snapshot2 = NS(**vars(batch))
        snapshot2.reqs = batch.reqs[:]
        sched.process_batch_result(snapshot2)

        # 3. Stray process_batch_result with unknown forward_iter increments unmatched_batch_results.
        stray = NS(**vars(batch))
        stray.forward_iter = 999
        stray.reqs = batch.reqs[:]
        sched.process_batch_result(stray)

        assert len(state.schedule_batches) == 2
        assert state.schedule_batches[0]["committed"] == [2, 4]
        assert state.schedule_batches[0]["verify_ct"] == [1, 1]
        assert "result_wall" in state.schedule_batches[0]
        assert state.schedule_batches[1]["committed"] == [2, 4]
        assert state.schedule_batches[1]["verify_ct"] == [2, 2]
        assert not state.pending_batches
        assert state.unmatched_batch_results == 1
    finally:
        state.stop_and_export()

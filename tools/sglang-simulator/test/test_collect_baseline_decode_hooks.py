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

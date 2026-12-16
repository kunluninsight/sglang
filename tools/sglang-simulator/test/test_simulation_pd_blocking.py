"""Direct BLOCKING 1P1D handoff and per-stage KV timing."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import requests
from sglang_simulator.simulation.sglang import disaggregation, live_pd
from sglang_simulator.simulation.sglang.kv_waves import (
    PrefillChunk,
    compute_request_state_bytes,
    extract_kv_layout,
    resolve_wave_options,
    waves_from_chunks,
)


def _stage(bpt, port=12345, *, state=0, rank=0, size=1):
    layout = dict(
        bytes_per_token=bpt,
        page_size=1,
        chunked_prefill_size=256,
        state_bytes_per_request=state,
    )
    return live_pd.PrefillStage(layout, port, rank=rank, size=size)


def _wait_published():
    publisher = live_pd._PREFILL_COMPLETION_PUBLISHER
    deadline = time.monotonic() + 3
    while publisher.pending_count() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert publisher.pending_count() == 0


def _live_req(room, port=12345):
    return SimpleNamespace(
        rid=str(room),
        bootstrap_room=room,
        bootstrap_host="127.0.0.1",
        _sim_bootstrap_host="127.0.0.1",
        _sim_bootstrap_port=port,
        origin_input_ids=[1] * 10,
        output_ids=[],
    )


@pytest.fixture(autouse=True)
def isolated_pd(monkeypatch):
    live_pd.reset_live_pd_state()
    monkeypatch.setattr(
        live_pd.ConfigManager,
        "_raw_config",
        {"kv_transfer_config": {"bandwidth_gbps": 1}},
    )
    yield
    live_pd.reset_live_pd_state()


@pytest.mark.pd_e2e
@pytest.mark.parametrize("direct", [True, False], ids=["http", "zmq"])
def test_live_blocking_1p1d_pp2_prefill_and_decode_e2e(tmp_path, monkeypatch, direct):
    """Exercise both transports with the same PP2 prefill and TP2 decode pair."""
    from test_simulation_sglang_serving import REPLAY_CONFIG, SGLangServingRunner

    from sglang.srt.utils.network import get_free_port

    monkeypatch.setenv("SGLANG_SIMULATOR_PD_LIVE_BLOCKING", "1" if direct else "0")
    table = tmp_path / "replay.json"
    table.write_text(json.dumps({"[[1, 128]]": 0.010, "[[128, 0]]": 0.080}))
    cfg = json.loads(REPLAY_CONFIG.read_text())
    cfg["predictor"].update(database_path=str(table), pp_comm_ms=2.0)
    cfg["kv_transfer_config"] = dict(
        bandwidth_gbps=1, alpha_us=50000, bootstrap_alpha_s=0.05
    )
    config = tmp_path / "sim.json"
    config.write_text(json.dumps(cfg))
    port = get_free_port()

    def generate(worker, room, suffix):
        payload = dict(
            input_ids=list(range(1000, 1128)) + [suffix] * 64,
            sampling_params=dict(max_new_tokens=4, ignore_eos=True, temperature=0),
            bootstrap_host="127.0.0.1",
            bootstrap_port=port,
            bootstrap_room=room,
            stream=True,
        )
        start = time.monotonic()
        first = meta = None
        with requests.post(
            worker.base_url + "/generate", json=payload, stream=True, timeout=60
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                meta = json.loads(line[5:])["meta_info"]
                if first is None and meta.get("completion_tokens"):
                    first = time.monotonic() - start
        assert meta is not None, "Missing metadata in /generate stream"
        return meta, first

    with ExitStack() as stack, ThreadPoolExecutor(2) as pool:

        def worker(role, *extra):
            server = SGLangServingRunner(
                config,
                tmp_path / role,
                mode="blocking",
                engine_args=(
                    "--disaggregation-mode",
                    role,
                    "--disaggregation-transfer-backend",
                    "mooncake",
                    "--tp-size",
                    "2",
                    "--page-size",
                    "64",
                    "--disable-overlap-schedule",
                    *extra,
                ),
            )
            stack.callback(server.shutdown)
            return server

        prefill = worker(
            "prefill",
            "--pp-size",
            "2",
            "--disaggregation-bootstrap-port",
            str(port),
            "--chunked-prefill-size",
            "256",
        )
        decode = worker("decode", "--disable-radix-cache")
        for room, suffix, cached in [(1001, 2000, 0), (1002, 3000, 128)]:
            pre = pool.submit(generate, prefill, room, suffix)
            dec = pool.submit(generate, decode, room, suffix)
            assert pre.result()[0]["cached_tokens"] == cached
            meta, ttft = dec.result()
            assert meta["completion_tokens"] == 4
            if not cached:
                # Cold prefill costs 80 ms and the transfer adds at least 50 ms.
                assert ttft >= 0.120


def test_direct_and_offline_transfer_same_bytes(monkeypatch):
    """A full page is billed for a partial tail. Mamba rides the last wave only."""
    monkeypatch.setattr(live_pd, "_post_room_complete", lambda *a, **kw: True)
    args = SimpleNamespace(
        page_size=64,
        kv_item_lens=[64 * 1024],
        state_types=["mamba", "dsa"],
        state_item_lens=[[2_000_000], [64 * 256]],
    )
    layout = extract_kv_layout(args, chunked_prefill_size=128)
    opts = resolve_wave_options({}, **layout)
    waves = waves_from_chunks(
        [PrefillChunk(t=1.0, extend_end=128), PrefillChunk(t=1.1, extend_end=129)],
        req_id="1",
        created_time=0,
        input_length=129,
        options=opts,
    )
    assert [wave.nbytes for wave in waves] == [128 * 1280, 64 * 1280 + 2_000_000]
    stage = live_pd.PrefillStage(layout, 12345)
    req = _live_req(1)
    req.origin_input_ids = [1] * 129
    stage.advance(req, 128, 1.0)
    assert stage.advance(req, 129, 1.1, final=True) == pytest.approx(
        1.1 + waves[-1].nbytes / 1e9
    )
    _wait_published()


def test_window_and_compressed_tail_bytes():
    args = SimpleNamespace(
        page_size=64,
        kv_item_lens=[6400],
        state_types=["swa", "block_scale_swa"],
        state_item_lens=[[10000], [1000]],
        state_window_tails=[128, 128],
    )
    layout = extract_kv_layout(args, 256)
    assert [compute_request_state_bytes(layout, n) for n in (64, 129, 512)] == [
        11000,
        33000,
        22000,
    ]
    tail = SimpleNamespace(
        page_size=64,
        kv_item_lens=[6400],
        state_types=["dsa_tail"],
        state_item_lens=[[128000]],
    )
    pool = SimpleNamespace(kpool_use_compress=True, index_kpool=128, tail_extra_slots=0)
    layout = extract_kv_layout(tail, 256, kv_pool=pool)
    assert compute_request_state_bytes(layout, 256) == 0
    assert compute_request_state_bytes(layout, 192) == 64000


def test_retry_uses_original_deadline_and_bound_host(monkeypatch):
    attempts = []

    def post(host, port, room, done, **kwargs):
        attempts.append((host, done))
        return len(attempts) > 1

    monkeypatch.setattr(live_pd, "_post_room_complete", post)
    monkeypatch.setitem(live_pd._PREFILL_BOOTSTRAP_HOSTS, 12345, "192.0.2.1")
    req = _live_req(1)
    stage = _stage(1000)
    done = stage.advance(req, 10, 1.0, final=True)
    _wait_published()
    assert stage.advance(req, 10, 2.0, final=True) is None
    assert attempts == [("192.0.2.1", done)] * 2


def test_stage_reports_are_idempotent_and_require_all_ranks():
    rooms = live_pd._RoomRegistry(2)
    assert rooms.complete(21, 0, 2, 10.0)
    assert rooms.complete(21, 0, 2, 10.0)
    assert not rooms.complete(21, 0, 2, 4.0)
    assert not rooms.complete(21, 0, 1, 7.0)
    with pytest.raises(ValueError):
        rooms.complete(21, 2, 2, 8.0)
    assert rooms.status([21]) == ({}, [])
    assert rooms.complete(21, 1, 2, 8.0)
    assert rooms.status([21]) == ({21: 10.0}, [])


@pytest.mark.parametrize("cancel", [True, False])
def test_decode_timeout_or_cancellation_releases_room(monkeypatch, cancel):
    from sglang.srt.disaggregation.base.conn import KVPoll

    poller = live_pd._DecodeRoomPoller()
    monkeypatch.setattr(poller, "_ensure_started", lambda: None)
    monkeypatch.setattr(live_pd, "_DECODE_ROOM_POLLER", poller)
    req = _live_req(42)
    assert live_pd.gate_decode(req, KVPoll.Success, 0.0) == KVPoll.Transferring
    wait = poller._pending[("127.0.0.1", 12345)][42]
    if not cancel:
        wait.started -= wait.timeout + 1
    assert (
        live_pd.gate_decode(req, KVPoll.Failed if cancel else KVPoll.Success, 1.0)
        == KVPoll.Failed
    )
    assert not poller._pending


def test_bootstrap_keep_alive_does_not_block_shutdown():
    import http.client
    import threading

    before = set(threading.enumerate())
    server = live_pd._SimulationBootstrapServer(port=0)
    conn = http.client.HTTPConnection("127.0.0.1", server._port, timeout=2)
    try:
        conn.request("GET", "/sim_pd/status?rooms=8")
        assert json.loads(conn.getresponse().read()) == {"ready": {}, "failed": []}
        assert conn.sock is not None
        shutdown = threading.Thread(target=server.shutdown, daemon=True)
        shutdown.start()
        shutdown.join(2)
        assert not shutdown.is_alive()
        assert all(t.daemon for t in set(threading.enumerate()) - before)
        assert 0 < live_pd._RoomHandler.timeout <= 5
    finally:
        conn.close()
        server.shutdown()


def test_room_status_lost_response_retries_do_not_hang():
    rooms = live_pd._RoomRegistry(2)
    for room in [1, 2]:
        assert rooms.complete(room, 0, 1, 10.0)
    for room in [2, 1, 2]:
        assert rooms.status([room]) == ({room: 10.0}, [])
    for room in range(3, 20):
        assert rooms.complete(room, 0, 1, 20.0)
        if room == 3:
            assert rooms.status([1]) == ({1: 10.0}, [])
        assert rooms.status([2]) == ({}, [2])
    assert not rooms.complete(2, 0, 1, 10.0)


def test_full_prefix_state_uses_one_wave(monkeypatch):
    monkeypatch.setattr(
        live_pd.ConfigManager,
        "_raw_config",
        {"kv_transfer_config": {"bandwidth_gbps": 1, "alpha_us": 10000}},
    )
    monkeypatch.setattr(live_pd, "_post_room_complete", lambda *a, **kw: True)
    stage = _stage(1_000_000, state=5_000_000)
    req = _live_req(1)
    stage.advance(req, 10, 1.0)
    assert stage.advance(req, 10, 1.0, final=True) == pytest.approx(1.025)
    assert req._sim_pd_progress[0].cursor.count == 1
    _wait_published()


def test_ring_rows_and_dcp_ownership():
    args = SimpleNamespace(
        page_size=16,
        state_types=["swa_ring", "draft_ring", "corrector_ring"],
        state_item_lens=[[10, 20], [5], [8]],
    )
    pool = SimpleNamespace(unified_swa_window=4, unified_swa_ring_size=128)
    draft = SimpleNamespace(paged=True, rows_per_req=16)
    corrector = SimpleNamespace(
        ring=SimpleNamespace(paged=False, window_left=2, dcp_size=2, dcp_rank=1)
    )
    layout = extract_kv_layout(
        args, 16, kv_pool=pool, draft_kv_ring=draft, corrector_context=corrector
    )
    assert "unmodeled_state_types" not in layout
    for spec in (layout, resolve_wave_options({}, **json.loads(json.dumps(layout)))):
        assert compute_request_state_bytes(spec, 1) == 30 + 80
        assert compute_request_state_bytes(spec, 6) == 4 * 30 + 80 + 2 * 8
        assert compute_request_state_bytes(spec, 7) == 4 * 30 + 80 + 8
    assert extract_kv_layout(args, 16)["unmodeled_state_types"] == args.state_types


def test_partial_state_metadata(caplog):

    for names, lens in [(["swa"], []), ([], [[4]])]:
        assert (
            extract_kv_layout(
                SimpleNamespace(
                    state_types=names, state_item_lens=lens, kv_item_lens=[22]
                ),
                2,
            )["bytes_per_token"]
            == 22
        )
    assert "state_item_lens" in caplog.text
    with pytest.raises(ValueError, match="state_types.*state_item_lens"):
        extract_kv_layout(
            SimpleNamespace(state_types=["swa", "mamba"], state_item_lens=[[4]]), 2
        )


@pytest.mark.parametrize("bad", ["0", "nan", "oops"])
def test_room_timeout_validated_at_registration(monkeypatch, bad):
    monkeypatch.setenv("SGLANG_SIMULATOR_PD_WAIT_TIMEOUT_S", bad)
    with pytest.raises(ValueError, match="SGLANG_SIMULATOR_PD_WAIT_TIMEOUT_S"):
        live_pd._DecodeRoomPoller().register_and_check("127.0.0.1", 12345, 1)


def test_prefill_posts_off_scheduler_and_reuses_connection(monkeypatch):
    import threading

    monkeypatch.setattr(
        live_pd.ConfigManager, "_raw_config", {"kv_transfer_config": {}}
    )
    server = live_pd._SimulationBootstrapServer(port=0)
    stage = _stage(100, server._port)
    handler = live_pd._RoomHandler.do_POST
    started, release = threading.Event(), threading.Event()
    connections = []

    def hold(self):
        connections.append(self.connection)
        started.set()
        release.wait(2)
        handler(self)

    monkeypatch.setattr(live_pd._RoomHandler, "do_POST", hold)
    try:
        with ThreadPoolExecutor(1) as worker:
            result = worker.submit(stage.advance, _live_req(20), 10, 1.0, final=True)
            try:
                assert started.wait(2)
                assert result.result(timeout=0.2) == 1.0
            finally:
                release.set()
        stage.advance(_live_req(21), 10, 2.0, final=True)
        _wait_published()
        assert len(connections) == 2 and connections[0] is connections[1]
        assert server._server.registry.status([20, 21]) == ({20: 1.0, 21: 2.0}, [])
    finally:
        release.set()
        server.shutdown()


def _direct_scheduler(monkeypatch, stage):
    from sglang_simulator.simulation.sglang import scheduler

    class Scheduler:
        sim_prefill_stage = stage
        sim_draft_distribution = SimpleNamespace(enabled=False)
        _create_generation_req = init_req_max_new_tokens = None

        def run_batch(self, batch, pp_proxy_tensors=None):
            return SimpleNamespace(
                pp_hidden_states_proxy_tensors=SimpleNamespace(tensors={})
            )

        def process_batch_result(self, batch, result):
            batch.reqs.pop(0)

        def release_prefill_sender(self, req, *, abort_sender):
            pass

        def _release_failed_transfer_req(self, req):
            pass

    monkeypatch.setattr(
        scheduler.C_SchedulerHook, "SIM_MODE", scheduler.SimulationMode.BLOCKING
    )
    monkeypatch.setattr(scheduler, "is_live_blocking_pd", lambda: True)
    scheduler.C_SchedulerHook.hook(Scheduler)
    return object.__new__(Scheduler)


def test_direct_stage_metadata_survives_reordering(monkeypatch):
    monkeypatch.setattr(
        live_pd.ConfigManager,
        "_raw_config",
        {"kv_transfer_config": {"bandwidth_gbps": 1, "bootstrap_alpha_s": 1.0}},
    )
    proxy = None
    for rank in range(2):
        stage = _stage(1_000_000, rank=rank, size=2)
        scheduler = _direct_scheduler(monkeypatch, stage)
        a, b = _live_req(1), _live_req(2)
        for req, end in [(a, 2), (b, 5)]:
            req.start_send_idx, req.extend_end = 0, end
            req._sim_created_wall_s = 1.0 if not rank else time.time() + 100
        batch = SimpleNamespace(
            reqs=[a, b], forward_mode=SimpleNamespace(is_extend=lambda: True)
        )
        result = scheduler.run_batch(batch, proxy)
        proxy = result.pp_hidden_states_proxy_tensors
        b.extend_end = 8
        scheduler.process_batch_result(batch, result)
        assert b._sim_created_wall_s == 1.0
        assert b._sim_pd_progress[rank].cursor.sent == 5


@pytest.mark.parametrize("path", ["abort", "release", "failed"])
def test_prefill_abort_notifies_decode_and_releases_rng(monkeypatch, path):
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.fake.conn import FakeKVSender

    monkeypatch.setattr(
        live_pd.ConfigManager,
        "_raw_config",
        {
            "kv_transfer_config": {
                "bandwidth_gbps": 1,
                "excursion": {
                    "bands": [{"probability": 1, "magnitude_s": {"0.001": 1}}]
                },
            }
        },
    )
    server = live_pd._SimulationBootstrapServer(port=0)
    stage = _stage(1000, server._port)

    class Req:
        pass

    req = Req()
    vars(req).update(vars(_live_req(5, server._port)))

    class Queue:
        scheduler = _direct_scheduler(monkeypatch, stage)

        def create_sender(self, req):
            req.disagg_kv_sender = FakeKVSender(None, "", req.bootstrap_room)

    monkeypatch.setattr(disaggregation, "is_live_blocking_pd", lambda: True)
    disaggregation.C_PrefillBootstrapQueueHook.hook(Queue)
    try:
        Queue().create_sender(req)
        stage.advance(req, 4, time.time())
        assert req.rid in stage.estimator.excursion._req_rngs
        assert (
            live_pd.gate_decode(req, KVPoll.Success, time.time()) == KVPoll.Transferring
        )
        if path == "abort":
            req.disagg_kv_sender.abort()
            assert req.disagg_kv_sender.poll() == KVPoll.Failed
        elif path == "release":
            Queue.scheduler.release_prefill_sender(req, abort_sender=False)
        else:
            Queue.scheduler._release_failed_transfer_req(req)
        assert not stage.estimator.excursion._req_rngs
        assert stage.advance(req, 10, time.time(), final=True) is None
        _wait_published()
        assert not server._server.registry.complete(5, 0, 1, 42.0)
        until = time.monotonic() + 2
        while live_pd.gate_decode(req, KVPoll.Success, time.time()) != KVPoll.Failed:
            assert time.monotonic() < until
            time.sleep(0.005)
    finally:
        server.shutdown()


def test_direct_attention_dp_concurrent_rooms(monkeypatch):
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.runtime_context import get_parallel

    server = live_pd._SimulationBootstrapServer(port=0)
    try:
        jobs = []
        for dp in range(2):
            with get_parallel().override(
                tp_size=2,
                tp_rank=dp,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=2,
                attn_dp_rank=dp,
                attn_cp_size=1,
            ):
                req = _live_req(30 + get_parallel().attn_dp_rank, server._port)
                for rank in range(2):
                    jobs.append(
                        (
                            _stage(
                                (1 + rank + dp) * 1_000_000,
                                server._port,
                                rank=rank,
                                size=2,
                            ),
                            req,
                        )
                    )
        with ThreadPoolExecutor(4) as pool:
            list(
                pool.map(
                    lambda pair: pair[0].advance(pair[1], 10, 1.0, final=True), jobs
                )
            )
        _wait_published()
        for (_, req), expected in zip(jobs[::2], (1.02, 1.03), strict=True):
            until = time.monotonic() + 2
            while live_pd.gate_decode(
                req, KVPoll.Success, expected - 0.001
            ) == KVPoll.Transferring and not hasattr(req, "_sim_pd_deadline"):
                assert time.monotonic() < until
                time.sleep(0.005)
            assert req._sim_pd_deadline == pytest.approx(expected)
            assert (
                live_pd.gate_decode(req, KVPoll.Success, expected - 0.001)
                == KVPoll.Transferring
            )
            assert (
                live_pd.gate_decode(req, KVPoll.Success, expected + 0.001)
                == KVPoll.Success
            )
    finally:
        server.shutdown()


def test_decode_poller_sleeps_when_only_completed_rooms_remain(monkeypatch):
    poller = live_pd._DecodeRoomPoller()
    poller._pending[("127.0.0.1", 12345)] = {1: live_pd._RoomWait(result=12.0)}

    def stop_after_one_wait(timeout):
        assert timeout is None
        raise StopIteration

    monkeypatch.setattr(poller._wakeup, "wait", stop_after_one_wait)
    with pytest.raises(StopIteration):
        poller._run()


def test_bootstrap_reclaims_idle_keep_alive(monkeypatch):
    import http.client

    monkeypatch.setattr(live_pd._RoomHandler, "timeout", 0.1)
    server = live_pd._SimulationBootstrapServer(port=0)
    conn = http.client.HTTPConnection("127.0.0.1", server._port, timeout=2)
    try:
        conn.request("GET", "/health")
        assert json.loads(conn.getresponse().read()) == {"ok": True}
        assert conn.sock.recv(1) == b""
    finally:
        conn.close()
        server.shutdown()

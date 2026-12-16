"""BLOCKING PD uses one PP control peer and the slowest stage's KV bytes."""

from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.sglang.disaggregation import (
    _WAVE_TIMES,
    _pp_wave_bytes,
    _wall_clock_endpoints,
)


def test_single_stage_page_bytes():
    layout = {"page_size": 64, "bytes_per_token": 128}
    assert _pp_wave_bytes([layout], 1, 64, True) == 8192


def test_stage_state_is_combined_before_selecting_bottleneck():
    layouts = [
        {"page_size": 8, "bytes_per_token": 10},
        {"page_size": 8, "bytes_per_token": 5, "state_bytes_per_request": 70},
    ]
    assert _pp_wave_bytes(layouts, 1, 8, False) == 80
    assert _pp_wave_bytes(layouts, 1, 10, True) == 110


@pytest.mark.parametrize(
    "sizes, expected_ms", [((10, 10), 10), ((10, 30), 30), ((30, 10), 30)]
)
def test_blocking_pd_handoff_gates_on_pp_rank_zero(monkeypatch, sizes, expected_ms):
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.runtime_context import get_parallel

    created_connections: list[tuple[str, bool]] = []

    class _FakeConnection:
        def __init__(self, address: str, decode: bool = False):
            created_connections.append((address, decode))
            self.sent: list[tuple] = []

        def send(self, op, room, *payload):
            self.sent.append((op, room, *payload))
            return True

        def abort(self, room):
            pass

    class _FakeSenderBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent = False

        def send(self, kv_indices, *args, **kwargs):
            self.has_sent = True

        def abort(self):
            pass

    class _FakeReceiverBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent_metadata = True

        def abort(self):
            pass

    monkeypatch.setattr(
        "sglang_simulator.simulation.sglang.disaggregation._RoomConnection",
        _FakeConnection,
    )

    layouts = [dict(page_size=1, bytes_per_token=size * 10**6) for size in sizes]
    sender_cls, create_receiver = _wall_clock_endpoints(
        _FakeSenderBase, _FakeReceiverBase
    )

    class _StubEstimator:
        alpha = 0.0
        bandwidth = 1e9

        def est_excursion(self, nbytes, room, wave_index):
            return 0.0

        def finish_request(self, room):
            pass

    mgr = SimpleNamespace(
        connections={},
        estimator=_StubEstimator(),
        stage_layouts=layouts,
    )

    # PP rank 0 opens the connection and sends timing for the heaviest stage.
    with get_parallel().override(attn_tp_rank=0, pp_rank=0, pp_size=2):
        s0 = sender_cls(mgr, "127.0.0.1:8998", 101)
        assert s0.connection is not None
        s0.send([0])
        ((op, _, payload),) = s0.connection.sent
        assert op == b"wave"
        assert _WAVE_TIMES.unpack(payload) == pytest.approx((0, expected_ms / 1000))
        r0 = create_receiver(mgr, "127.0.0.1:8998", 101)
        assert r0.connection is not None
    assert len(created_connections) == 1

    # PP rank 1 does not open a duplicate connection or overwrite PP rank 0's peer.
    mgr_rank1 = SimpleNamespace(
        connections={},
        estimator=_StubEstimator(),
        stage_layouts=layouts,
    )
    with get_parallel().override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        s1 = sender_cls(mgr_rank1, "127.0.0.1:8998", 101)
        assert s1.connection is None
        assert s1.handoff() == KVPoll.Success
        r1 = create_receiver(mgr_rank1, "127.0.0.1:8998", 101)
        assert r1.connection is None
        assert r1.handoff() == KVPoll.Success
    assert len(created_connections) == 1


def test_offline_uses_whole_stage_payload_for_each_wave():
    from sglang_simulator.simulation.sglang.kv_waves import (
        PrefillChunk,
        resolve_wave_options,
        waves_from_chunks,
    )

    kv = dict(page_size=8, bytes_per_token=10, chunked_prefill_size=8)
    state = dict(kv, bytes_per_token=5, state_bytes_per_request=70)
    options = resolve_wave_options({}, **kv, stage_layouts=[kv, state])
    waves = waves_from_chunks(
        [PrefillChunk(1, 8), PrefillChunk(2, 10)],
        req_id="heterogeneous",
        created_time=0,
        input_length=10,
        options=options,
    )
    assert [(w.tokens, w.nbytes) for w in waves] == [(8, 80), (2, 110)]


def test_state_only_stage_skips_empty_intermediate_sends():
    from sglang_simulator.simulation.sglang.kv_waves import (
        PrefillChunk,
        resolve_wave_options,
        waves_from_chunks,
    )

    options = resolve_wave_options(
        {},
        page_size=8,
        bytes_per_token=0,
        state_bytes_per_request=100,
        chunked_prefill_size=8,
    )
    waves = waves_from_chunks(
        [PrefillChunk(1, 8), PrefillChunk(2, 10)],
        req_id="state",
        created_time=0,
        input_length=10,
        options=options,
    )
    assert [(w.wave_index, w.emit, w.nbytes) for w in waves] == [(0, 2, 100)]


@pytest.mark.parametrize("split", [False, True])
def test_paired_sender_bills_state_once_on_empty_tail(monkeypatch, split):
    from sglang.srt.disaggregation.fake.conn import FakeKVSender
    from sglang.srt.runtime_context import get_parallel

    waves = []

    def send(op, room, payload):
        waves.append(_WAVE_TIMES.unpack(payload))
        return True

    monkeypatch.setattr(
        "sglang_simulator.simulation.sglang.disaggregation._RoomConnection",
        lambda *a, **kw: SimpleNamespace(send=send),
    )
    mgr = SimpleNamespace(
        connections={},
        stage_layouts=(),
        estimator=SimpleNamespace(alpha=0.1, bandwidth=100, est_excursion=lambda *a: 0),
    )
    sender, _ = _wall_clock_endpoints(FakeKVSender, object)
    with get_parallel().override(attn_tp_rank=0, pp_rank=0):
        early = sender(mgr, "127.0.0.1:8998", 12)
        early.init(1)
        early.send([0])
        assert not waves
        active = sender(mgr, "127.0.0.1:8998", 13)
        active.init(2)
        mgr.stage_layouts = (
            dict(page_size=4, bytes_per_token=5, state_bytes_per_request=60),
        )
        if split:
            active.send([0], state_indices=[])
            active.send([1])
        else:
            active.send([0, 1], state_indices=None)
        active.send([], state_indices=[[0]])
    assert waves == ([(0.1, 0.2), (0.1, 0.8)] if split else [(0.1, 1.0)])


def test_paired_zmq_concurrent_rooms_timeout_and_recovery(monkeypatch):
    import zmq
    from sglang_simulator.simulation.sglang import disaggregation as pd

    from sglang.srt.utils.network import get_free_port

    monkeypatch.setattr(pd, "_room_timeout", lambda: 0.4)
    port = get_free_port()
    server = pd._PrefillBootstrapServer("127.0.0.1", port)
    endpoint = f"tcp://127.0.0.1:{port}"
    prefill, decode = pd._connect(endpoint), pd._connect(endpoint)

    def receive(peer):
        assert peer.poll(2500, zmq.POLLIN)
        return peer.recv_multipart()

    try:
        # The unmatched room must expire without blocking the other two.
        prefill.send_multipart([b"P", b"unmatched"])
        for room in (b"left", b"right"):
            prefill.send_multipart([b"P", room])
            decode.send_multipart([b"D", room])
            for peer in (prefill, decode):
                assert receive(peer) == [room, b"ok"]
        decode.send_multipart([b"load", b"", b"\x02"])
        for room in (b"right", b"left"):
            prefill.send_multipart([b"wave", room, _WAVE_TIMES.pack(0.0, 0.005)])
            for peer in (prefill, decode):
                peer.send_multipart([b"finish", room])
        assert {tuple(receive(prefill)) for _ in range(2)} == {
            (b"left", b"ok"),
            (b"right", b"ok"),
        }
        events = {b"left": [], b"right": []}
        for _ in range(6):
            room, status = receive(decode)
            events[room].append(status)
        assert all(seq == [b"on", b"off", b"ok"] for seq in events.values())
        assert receive(prefill) == [b"unmatched", b"failed"]
        decode.send_multipart([b"D", b"unmatched"])
        assert receive(decode) == [b"unmatched", b"failed"]
        for peer, role in ((prefill, b"P"), (decode, b"D")):
            peer.send_multipart([role, b"next"])
        for peer in (prefill, decode):
            assert receive(peer) == [b"next", b"ok"]
        prefill.send_multipart([b"abort", b"next"])
        for peer in (prefill, decode):
            assert receive(peer) == [b"next", b"failed"]
    finally:
        prefill.close(linger=0)
        decode.close(linger=0)
        server.shutdown()

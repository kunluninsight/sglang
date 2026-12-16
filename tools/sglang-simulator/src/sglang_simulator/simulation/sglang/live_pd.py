"""Direct BLOCKING 1P1D transport, enabled with SGLANG_SIMULATOR_PD_LIVE_BLOCKING.

Each Prefill stage publishes its own transfer deadline to the bootstrap server.
Decode polls asynchronously and waits for the last stage. This protocol uses
wall-clock timestamps, so the hosts must have synchronized clocks.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from sglang_simulator.simulation.manager.config import ConfigManager
from sglang_simulator.simulation.sglang.kv_transfer import KVTransferEstimator
from sglang_simulator.simulation.sglang.kv_waves import (
    PrefillChunk,
    WaveCursor,
    resolve_wave_options,
)

logger = logging.getLogger(__name__)

# Decode-side asynchronous batch polling for BLOCKING live 1P1D mode.
_DECODE_POLL_INTERVAL_S = 0.002
_DECODE_BATCH_MAX_ROOMS = 256
_WAIT_TIMEOUT_ENV = "SGLANG_SIMULATOR_PD_WAIT_TIMEOUT_S"


def _decode_wait_timeout():
    value = os.getenv(_WAIT_TIMEOUT_ENV, "600")
    message = f"{_WAIT_TIMEOUT_ENV} must be finite and positive, got {value!r}"
    try:
        seconds = float(value)
    except ValueError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(message)
    return seconds


_PREFILL_WAVE_LOCK = threading.Lock()
_PREFILL_BOOTSTRAP_HOSTS: dict[int, str] = {}
_PREFILL_PUBLISH_RETRY_S = 0.02
_PREFILL_PUBLISH_TIMEOUT_S = 30.0


def reset_live_pd_state() -> None:
    _PREFILL_COMPLETION_PUBLISHER.reset()
    _DECODE_ROOM_POLLER.reset()
    with _PREFILL_WAVE_LOCK:
        _PREFILL_BOOTSTRAP_HOSTS.clear()


@dataclass
class _Progress:
    cursor: WaveCursor = field(default_factory=WaveCursor)
    done: float = 0.0
    published: bool = False


class PrefillStage:
    """One scheduler owns a link. The request owns its progress until retirement."""

    def __init__(
        self,
        layout,
        port,
        *,
        host=None,
        rank=0,
        size=1,
        dist_init_addr=None,
        node_rank=0,
    ):
        self.rank = rank
        self.size = size
        self.host = _resolve_prefill_bootstrap_host(
            port, host, dist_init_addr=dist_init_addr, node_rank=node_rank
        )
        self.port = port
        self.free_at = 0.0
        config = ConfigManager.get_kv_transfer_config()
        self.options = resolve_wave_options(config, **layout)
        self.estimator = None
        if config:
            bandwidth = None
            if config.get("bandwidth_gbps") is None and not config.get("network"):
                hw = ConfigManager.get_accelerator_info()
                if hw.inter_node_bandwidth_gb is not None:
                    bandwidth = hw.inter_node_bw
            self.estimator = KVTransferEstimator(config, bandwidth)

    def _progress(self, req):
        from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

        # Warmups and health probes reuse room zero without a Decode peer.
        if req.bootstrap_room is None or req.bootstrap_host in (
            None,
            FAKE_BOOTSTRAP_HOST,
        ):
            return None
        if not hasattr(req, "_sim_pd_progress"):
            req._sim_pd_progress = {}
        stages = req._sim_pd_progress
        if self.rank not in stages:
            stages[self.rank] = _Progress()
        return stages[self.rank]

    def abort(self, req):
        progress = self._progress(req)
        if progress is not None and not progress.published:
            self._publish(req, progress, None)

    def _publish(self, req, progress, done):
        if self.estimator is not None:
            self.estimator.finish_request(str(req.rid))
        progress.published = True
        _PREFILL_COMPLETION_PUBLISHER.enqueue(
            self.host,
            self.port,
            req.bootstrap_room,
            done,
            pp_rank=self.rank,
            pp_size=self.size,
            rid=str(req.rid),
        )

    def advance(
        self, req, end: int, now: float, *, final: bool = False
    ) -> Optional[float]:
        progress = self._progress(req)
        if progress is None or progress.published:
            return None
        rid = str(req.rid)
        if getattr(req, "_sim_created_wall_s", None) is None:
            req._sim_created_wall_s = now
        if self.estimator is not None:
            wave = progress.cursor.advance(
                rid,
                PrefillChunk(now, end),
                input_length=len(req.origin_input_ids),
                created_time=req._sim_created_wall_s,
                options=self.options,
                final=final,
            )
            if wave is not None and wave.nbytes:
                service = self.estimator.est_service_dur(wave.nbytes)
                jitter = self.estimator.est_excursion(wave.nbytes, rid, wave.wave_index)
                self.free_at = max(wave.emit, self.free_at) + service + jitter
                progress.done = self.free_at
        done = max(now, progress.done)
        if final:
            self._publish(req, progress, done)
        return done


def _parse_host_from_dist_init_addr(dist_init_addr: Optional[str]) -> Optional[str]:
    if not dist_init_addr:
        return None
    addr = str(dist_init_addr).strip()
    if not addr:
        return None
    if addr.startswith("[") and "]" in addr:
        return addr[1 : addr.index("]")]
    return addr.rsplit(":", 1)[0]


def _resolve_prefill_bootstrap_host(
    bootstrap_port: int,
    bootstrap_host: Optional[str] = None,
    *,
    dist_init_addr: Optional[str] = None,
    node_rank: int = 0,
) -> str:
    if int(node_rank) > 0:
        primary_host = _parse_host_from_dist_init_addr(dist_init_addr)
        if primary_host and primary_host not in ("", "0.0.0.0", "::"):
            return primary_host
    if bootstrap_host and bootstrap_host not in ("", "0.0.0.0", "::"):
        return str(bootstrap_host)
    with _PREFILL_WAVE_LOCK:
        return _PREFILL_BOOTSTRAP_HOSTS.get(int(bootstrap_port), "127.0.0.1")


class _PrefillCompletionPublisher:
    """Publish completion or abort (no deadline) off the scheduler thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        # (host, port, room, pp_rank) -> (done_wall_s, pp_size, rid, enqueued_mono)
        self._pending: dict[
            tuple[str, int, int, int], tuple[Optional[float], int, str, float]
        ] = {}
        self._thread: Optional[threading.Thread] = None

    def _ensure_started(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run,
            name="sim-pd-prefill-publisher",
            daemon=True,
        )
        self._thread.start()

    def enqueue(
        self,
        host: str,
        port: int,
        room: int,
        done_wall_s: Optional[float],
        *,
        pp_rank: int = 0,
        pp_size: int = 1,
        rid: str = "",
    ) -> None:
        key = (str(host), int(port), int(room), int(pp_rank))
        with self._lock:
            self._pending[key] = (
                done_wall_s,
                max(1, int(pp_size)),
                str(rid),
                time.monotonic(),
            )
            self._ensure_started()
            self._wakeup.set()

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def reset(self) -> None:
        with self._lock:
            self._pending.clear()
            self._wakeup.set()

    def _run(self) -> None:
        conns = {}
        while True:
            with self._lock:
                self._wakeup.clear()
                snapshot = list(self._pending.items())
            if not snapshot:
                if not self._wakeup.wait(2.0 if conns else None):
                    for conn in conns.values():
                        conn.close()
                    conns.clear()
                continue
            for key, item in snapshot:
                host, port, room, pp_rank = key
                peer = (host, port)
                if peer not in conns:
                    conns[peer] = http.client.HTTPConnection(host, port, timeout=0.5)
                done, size, rid, started = item
                try:
                    delivered = _post_room_complete(
                        host,
                        port,
                        room,
                        done,
                        pp_rank=pp_rank,
                        pp_size=size,
                        conn=conns[peer],
                    )
                except ValueError as exc:
                    logger.error("Permanent error publishing %s: %s", rid, exc)
                else:
                    if not delivered:
                        conns.pop(peer).close()
                    if (
                        not delivered
                        and time.monotonic() - started < _PREFILL_PUBLISH_TIMEOUT_S
                    ):
                        continue
                    if not delivered:
                        logger.error(
                            "PD publish timed out for room=%s rid=%s stage=%s peer=%s:%s",
                            room,
                            rid,
                            pp_rank,
                            host,
                            port,
                        )
                with self._lock:
                    if self._pending.get(key) is item:
                        self._pending.pop(key)
            self._wakeup.wait(_PREFILL_PUBLISH_RETRY_S)


_PREFILL_COMPLETION_PUBLISHER = _PrefillCompletionPublisher()


def _post_room_complete(
    host: str,
    port: int,
    room: int,
    done_wall_s: Optional[float],
    *,
    pp_rank: int = 0,
    pp_size: int = 1,
    conn=None,
) -> bool:
    path = "/sim_pd/abort" if done_wall_s is None else "/sim_pd/complete"
    payload = json.dumps(
        dict(room=room, done_wall_s=done_wall_s, pp_rank=pp_rank, pp_size=pp_size)
    )
    own_connection = conn is None
    if own_connection:
        conn = http.client.HTTPConnection(host, port, timeout=0.5)
    try:
        conn.request("POST", path, payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        response.read()
        if response.status == 200:
            return True
        if 400 <= response.status < 500:
            raise ValueError(
                f"Rejected PD completion for room {room} stage {pp_rank}: HTTP {response.status}"
            )
        logger.warning(
            "Room %s stage %s POST to %s:%s returned HTTP %s",
            room,
            pp_rank,
            host,
            port,
            response.status,
        )
    except (OSError, http.client.HTTPException) as exc:
        logger.warning(
            "Room %s stage %s POST to %s:%s failed: %s", room, pp_rank, host, port, exc
        )
    finally:
        if own_connection:
            conn.close()
    return False


def _query_room_status(host: str, port: int, room: int) -> Optional[float]:
    conn = http.client.HTTPConnection(host, port, timeout=1)
    try:
        conn.request("GET", f"/sim_pd/status?room={room}")
        response = conn.getresponse()
        data = json.loads(response.read())
        return data.get("done_wall_s")
    finally:
        conn.close()


def _query_rooms_status_batch_ex(host, port, rooms, conns):
    """One connection per peer. Transient disconnects retry on the next poll."""
    key = (host, port)
    ready, failed = {}, set()
    for start in range(0, len(rooms), _DECODE_BATCH_MAX_ROOMS):
        chunk = rooms[start : start + _DECODE_BATCH_MAX_ROOMS]
        query = ",".join(map(str, chunk))
        if key not in conns:
            conns[key] = http.client.HTTPConnection(host, port, timeout=0.5)
        conn = conns[key]
        try:
            conn.request("GET", f"/sim_pd/status?rooms={query}")
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise ValueError(f"HTTP {resp.status}")
            data = json.loads(body)
            if not isinstance(data, dict) or not isinstance(data.get("ready"), dict):
                raise ValueError("missing room deadlines")
            for room, deadline in data["ready"].items():
                if not math.isfinite(float(deadline)):
                    raise ValueError("nonfinite room deadline")
                ready[int(room)] = float(deadline)
            failed.update(map(int, data.get("failed", ())))
        except (
            OSError,
            http.client.HTTPException,
            TypeError,
            ValueError,
            OverflowError,
        ) as exc:
            logger.debug("Polling PD rooms at %s:%s failed: %s", host, port, exc)
            conns.pop(key).close()
            break
    return ready, failed


@dataclass
class _RoomWait:
    started: float = field(default_factory=time.monotonic)
    timeout: float = field(default_factory=_decode_wait_timeout)
    result: float | str | None = None


class _DecodeRoomPoller:
    """The scheduler only reads local state. One background worker batches HTTP by peer."""

    def __init__(self):
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._pending: dict[tuple[str, int], dict[int, _RoomWait]] = {}
        self._thread = None

    def _ensure_started(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._run, name="sim-pd-decode-poller", daemon=True
            )
            self._thread.start()

    def register_and_check(self, host, port, room):
        with self._lock:
            rooms = self._pending.setdefault((host, port), {})
            if room not in rooms:
                rooms[room] = _RoomWait()
                self._ensure_started()
                self._wakeup.set()
            wait = rooms[room]
            if isinstance(wait.result, float):
                return wait.result
            return None

    def check_failed(self, host, port, room):
        with self._lock:
            wait = self._pending.get((host, port), {}).get(room)
            if wait is None or isinstance(wait.result, float):
                return None
            if isinstance(wait.result, str):
                return wait.result
            limit = wait.timeout
            if time.monotonic() - wait.started >= limit:
                return f"wait_timeout({limit:.3f}s)"
        return None

    def unregister(self, host, port, room):
        with self._lock:
            key = (host, port)
            rooms = self._pending.get(key)
            if rooms is not None:
                rooms.pop(room, None)
                if not rooms:
                    del self._pending[key]
                    self._wakeup.set()

    def reset(self):
        with self._lock:
            self._pending.clear()
            self._wakeup.set()

    def _run(self):
        conns = {}
        while True:
            with self._lock:
                self._wakeup.clear()
                snapshot = {
                    key: {r: wait for r, wait in rooms.items() if wait.result is None}
                    for key, rooms in self._pending.items()
                }
            snapshot = {key: waits for key, waits in snapshot.items() if waits}
            for key in conns.keys() - snapshot.keys():
                conns.pop(key).close()
            for (host, port), waits in snapshot.items():
                ready, failed = _query_rooms_status_batch_ex(
                    host, port, list(waits), conns
                )
                # Cancellation drops the wait object. A late response can only
                # update that old object, even if the same room ID is reused.
                with self._lock:
                    for room, wait in waits.items():
                        wait.result = (
                            "bootstrap_evicted" if room in failed else ready.get(room)
                        )
            self._wakeup.wait(_DECODE_POLL_INTERVAL_S if snapshot else None)


_DECODE_ROOM_POLLER = _DecodeRoomPoller()


def gate_decode(req, poll, now):
    """Only release a matched request once the slowest stage deadline has passed."""
    from sglang.srt.disaggregation.base.conn import KVPoll

    host = getattr(req, "_sim_bootstrap_host", None)
    port = getattr(req, "_sim_bootstrap_port", None)
    room = getattr(req, "bootstrap_room", None)
    if not host or not port or room is None:
        return poll
    key = (host, port, room)
    poller = _DECODE_ROOM_POLLER
    if poll == KVPoll.Failed:
        poller.unregister(*key)
        return poll
    done = getattr(req, "_sim_pd_deadline", None)
    if done is None:
        done = poller.register_and_check(*key)
        if done is None:
            reason = poller.check_failed(*key)
            if reason is None:
                return KVPoll.Transferring if poll == KVPoll.Success else poll
            logger.error(
                "Simulated PD Decode failing room=%s (rid=%s) from %s:%s due to %s",
                room,
                req.rid,
                host,
                port,
                reason,
            )
            poller.unregister(*key)
            return KVPoll.Failed
        req._sim_pd_deadline = done
        poller.unregister(*key)
    if poll == KVPoll.Success and now < done:
        return KVPoll.Transferring
    return poll


@dataclass
class _Room:
    size: int
    stages: dict[int, float] = field(default_factory=dict)


class _RoomRegistry:
    """A retry is idempotent. A partial room never releases Decode."""

    def __init__(self, capacity):
        self.capacity = max(1, capacity)
        self.lock = threading.Lock()
        self.rooms: dict[int, _Room] = {}
        # Insertion order is first read order, independent of retries.
        self.read: dict[int, None] = {}
        self.evicted: dict[int, None] = {}

    def complete(self, room, rank, size, done):
        if not 0 <= rank < size or not math.isfinite(done):
            raise ValueError("invalid stage or deadline")
        with self.lock:
            if room in self.evicted:
                return False
            entry = self.rooms.setdefault(room, _Room(size))
            if entry.size != size or entry.stages.get(rank, done) != done:
                return False
            entry.stages[rank] = done
            if len(self.rooms) > self.capacity:
                self._evict()
        return True

    def abort(self, room):
        with self.lock:
            self._fail(room)

    def _fail(self, room):
        self.rooms.pop(room, None)
        self.read.pop(room, None)
        # A GET is not an acknowledgement. Keep a bounded failure history
        # even for previously read rooms in case the response was lost.
        self.evicted[room] = None
        if len(self.evicted) > max(10000, self.capacity):
            del self.evicted[next(iter(self.evicted))]

    def _evict(self):
        # Prefer the oldest read room over any room still awaiting a reader.
        self._fail(next(iter(self.read or self.rooms)))

    def status(self, ids):
        ready, failed = {}, []
        with self.lock:
            for room in ids:
                if room in self.evicted:
                    failed.append(room)
                entry = self.rooms.get(room)
                if entry is not None and len(entry.stages) == entry.size:
                    ready[room] = max(entry.stages.values())
                    self.read.setdefault(room, None)
        return ready, failed


class _RoomHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 5.0  # Bound idle keep-alive reads on the daemon handler threads.

    def log_message(self, format, *args):
        logger.debug(format, *args)

    def _reply(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            return self._reply({"ok": True})
        if parsed.path != "/sim_pd/status":
            return self.send_error(404)
        args = parse_qs(parsed.query)
        batch = "rooms" in args
        try:
            ids = (
                [int(n) for part in args["rooms"] for n in part.split(",")]
                if batch
                else [int(args["room"][0])]
            )
        except (ValueError, KeyError):
            return self.send_error(400)
        ready, failed = self.server.registry.status(ids)
        if batch:
            return self._reply({"ready": ready, "failed": failed})
        if ready:
            return self._reply({"ready": True, "done_wall_s": ready[ids[0]]})
        return self._reply({"ready": False, "failed": bool(failed)})

    def do_POST(self):
        if self.path not in ("/sim_pd/complete", "/sim_pd/abort"):
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                return self.send_error(400)
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                return self.send_error(400)
            if self.path == "/sim_pd/abort":
                self.server.registry.abort(int(data["room"]))
                return self._reply({"ok": True})
            accepted = self.server.registry.complete(
                int(data["room"]),
                int(data.get("pp_rank", 0)),
                int(data.get("pp_size", 1)),
                float(data["done_wall_s"]),
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            return self.send_error(400)
        if not accepted:
            return self.send_error(409)
        self._reply({"ok": True})


class _SimulationBootstrapServer:
    """Direct mode registry on the native Prefill bootstrap port."""

    def __init__(self, host="127.0.0.1", port=None, *, max_rooms=10000, **kwargs):
        bind_host = "0.0.0.0" if host in ("0.0.0.0", "::", "") else host
        connect_host = "127.0.0.1" if bind_host == "0.0.0.0" else bind_host
        self._server = ThreadingHTTPServer((bind_host, int(port)), _RoomHandler)
        self._port = self._server.server_port
        self._server.registry = _RoomRegistry(max_rooms)
        with _PREFILL_WAVE_LOCK:
            _PREFILL_BOOTSTRAP_HOSTS[self._port] = connect_host
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name=f"sim-pd-bootstrap-{port}",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Started live BLOCKING PD simulated bootstrap server on %s:%s",
            bind_host,
            port,
        )

    def shutdown(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join()
            self._server = None
        if self._port is not None:
            with _PREFILL_WAVE_LOCK:
                _PREFILL_BOOTSTRAP_HOSTS.pop(self._port, None)
            self._port = None

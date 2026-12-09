"""PD disaggregation hooks: run SGLang's disaggregated path without a network.

`FAKE_BOOTSTRAP_HOST` selects SGLang's fake KV sender and receiver. It is only
applied after `Req.__init__`, which would otherwise keep the request out of the
radix cache as it does for warmup requests.

- In ``OFFLINE`` mode (``PDDisaggBenchmarkRunner``), the runner executes prefill
  and decode in two offline passes and injects ``kv_xfer_visible_s`` via
  ``custom_params["simulation"]``; decode holds each fake transfer until that
  virtual-clock completion time.
- In ``BLOCKING`` mode (live two-server HTTP 1P1D), ``_SimulationBootstrapServer``
  serves a lightweight HTTP room registry on ``bootstrap_port``. Prefill computes
  pipelined per-chunk KV transfer waves via ``KVTransferEstimator`` and posts each
  room's ``done_wall_s`` when the final prefill chunk finishes; decode polls that
  room status and holds ``KVPoll.Transferring`` until ``time.time() >= done_wall_s``.
"""

from __future__ import annotations

import http.client
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager.config import ConfigManager
from sglang_simulator.simulation.manager.env import Envs
from sglang_simulator.simulation.manager.state import StateManager
from sglang_simulator.simulation.sglang.kv_transfer import KVTransferEstimator
from sglang_simulator.simulation.types import SimulationMode

logger = logging.getLogger(__name__)

# Decode-side asynchronous batch polling for BLOCKING live 1P1D mode.
_DECODE_POLL_INTERVAL_S = 0.002
_DECODE_HTTP_LOCAL = threading.local()
_DECODE_BATCH_MAX_ROOMS = 256
_DECODE_READY_CACHE_LIMIT = 10000

# Prefill-side live wave transfer tracker for BLOCKING 1P1D mode.
_PREFILL_WAVE_LOCK = threading.Lock()
_PREFILL_ESTIMATOR: Optional[KVTransferEstimator] = None
_PREFILL_ESTIMATOR_INIT = False
_PREFILL_BOOTSTRAP_ALPHA_S: float = 0.0
_PREFILL_LINK_FREE_AT: float = 0.0
_PREFILL_REQ_DONE_AT: dict[str, float] = {}
_PREFILL_REQ_SENT_TOKENS: dict[str, int] = {}
_PREFILL_REQ_STATE_BYTES_SENT: dict[str, int] = {}
# Chunks ready before decode bootstrap completes are merged into one wave once
# bootstrap finishes (matching OFFLINE ``waves_from_chunks``).
_PREFILL_REQ_BUFFERED_TOKENS: dict[str, int] = {}
_PREFILL_REQ_BUFFERED_BYTES: dict[str, int] = {}
_PREFILL_BOOTSTRAP_HOSTS: dict[int, str] = {}
_PREFILL_PUBLISH_RETRY_S = 0.02
_PREFILL_PUBLISH_TIMEOUT_S = 30.0


def _is_blocking_mode() -> bool:
    return SimulationMode(Envs.simulation_mode()) == SimulationMode.BLOCKING


def _get_prefill_estimator() -> tuple[Optional[KVTransferEstimator], float]:
    global _PREFILL_ESTIMATOR, _PREFILL_ESTIMATOR_INIT, _PREFILL_BOOTSTRAP_ALPHA_S
    if _PREFILL_ESTIMATOR_INIT:
        return _PREFILL_ESTIMATOR, _PREFILL_BOOTSTRAP_ALPHA_S
    _PREFILL_ESTIMATOR_INIT = True
    try:
        kv_cfg = ConfigManager.get_kv_transfer_config()
    except Exception:
        kv_cfg = {}
    # Match OFFLINE runner and README: when kv_transfer_config is omitted or
    # empty, skip KV transfer modelling so Decode starts immediately after Prefill.
    if not kv_cfg:
        return None, 0.0

    accel_bw: Optional[float] = None
    try:
        hw = ConfigManager.get_accelerator_info()
        if hw is not None and getattr(hw, "inter_node_bandwidth_gb", None) is not None:
            accel_bw = float(hw.inter_node_bw)
    except Exception:
        accel_bw = None

    _PREFILL_BOOTSTRAP_ALPHA_S = max(0.0, float(kv_cfg.get("bootstrap_alpha_s", 0.0)))
    if (
        kv_cfg.get("bandwidth_gbps") is not None
        or kv_cfg.get("network")
        or accel_bw is not None
    ):
        _PREFILL_ESTIMATOR = KVTransferEstimator(
            kv_cfg, accelerator_bandwidth=accel_bw
        )
        logger.info(
            "Live BLOCKING PD KV transfer model: %s (bootstrap_alpha_s=%.4f)",
            _PREFILL_ESTIMATOR.describe(),
            _PREFILL_BOOTSTRAP_ALPHA_S,
        )
    return _PREFILL_ESTIMATOR, _PREFILL_BOOTSTRAP_ALPHA_S


def reset_live_pd_state() -> None:
    """Reset process-local live BLOCKING PD caches (for tests and fresh runs)."""
    global _PREFILL_ESTIMATOR, _PREFILL_ESTIMATOR_INIT, _PREFILL_BOOTSTRAP_ALPHA_S
    global _PREFILL_LINK_FREE_AT
    with _PREFILL_WAVE_LOCK:
        _PREFILL_ESTIMATOR = None
        _PREFILL_ESTIMATOR_INIT = False
        _PREFILL_BOOTSTRAP_ALPHA_S = 0.0
        _PREFILL_LINK_FREE_AT = 0.0
        _PREFILL_REQ_DONE_AT.clear()
        _PREFILL_REQ_SENT_TOKENS.clear()
        _PREFILL_REQ_STATE_BYTES_SENT.clear()
        _PREFILL_REQ_BUFFERED_TOKENS.clear()
        _PREFILL_REQ_BUFFERED_BYTES.clear()
        _PREFILL_BOOTSTRAP_HOSTS.clear()
    _PREFILL_COMPLETION_PUBLISHER.reset()
    _DECODE_ROOM_POLLER.reset()


def record_blocking_prefill_wave(
    rid: str,
    *,
    num_tokens: int,
    bytes_per_token: float,
    wave_ready_wall_s: float,
    wave_index: int = 0,
    extra_bytes: int = 0,
    req_created_wall_s: Optional[float] = None,
    flush: bool = False,
) -> float:
    """Advance the modelled KV transfer link for one prefill wave in BLOCKING mode."""
    global _PREFILL_LINK_FREE_AT
    estimator, bootstrap_alpha_s = _get_prefill_estimator()
    tokens = max(0, int(num_tokens))
    extra = max(0, int(extra_bytes))
    bootstrap_origin = (
        wave_ready_wall_s
        if req_created_wall_s is None
        else float(req_created_wall_s)
    )
    bootstrap_done = bootstrap_origin + bootstrap_alpha_s
    # Overlap Decode bootstrap handshake with prefill computation, matching
    # OFFLINE ``waves_from_chunks``: chunks finishing before bootstrap_done are
    # buffered and merged into a single send once bootstrap completes (or on flush).
    wave_ready = max(wave_ready_wall_s, bootstrap_done)
    with _PREFILL_WAVE_LOCK:
        if not flush and wave_ready_wall_s < bootstrap_done:
            if tokens > 0:
                _PREFILL_REQ_BUFFERED_TOKENS[rid] = (
                    _PREFILL_REQ_BUFFERED_TOKENS.get(rid, 0) + tokens
                )
                _PREFILL_REQ_SENT_TOKENS[rid] = (
                    _PREFILL_REQ_SENT_TOKENS.get(rid, 0) + tokens
                )
            if extra > 0:
                _PREFILL_REQ_BUFFERED_BYTES[rid] = (
                    _PREFILL_REQ_BUFFERED_BYTES.get(rid, 0) + extra
                )
                _PREFILL_REQ_STATE_BYTES_SENT[rid] = (
                    _PREFILL_REQ_STATE_BYTES_SENT.get(rid, 0) + extra
                )
            done = max(_PREFILL_REQ_DONE_AT.get(rid, 0.0), bootstrap_done)
            _PREFILL_REQ_DONE_AT[rid] = done
            return done

        buf_tokens = _PREFILL_REQ_BUFFERED_TOKENS.pop(rid, 0)
        buf_bytes = _PREFILL_REQ_BUFFERED_BYTES.pop(rid, 0)
        total_tokens = tokens + buf_tokens
        total_extra = extra + buf_bytes
        nbytes = max(0, int(round(total_tokens * bytes_per_token))) + total_extra
        if estimator is not None and nbytes > 0:
            service = estimator.est_service_dur(nbytes)
            excursion = estimator.est_excursion(nbytes, rid, wave_index)
            start = max(wave_ready, _PREFILL_LINK_FREE_AT)
            done = start + service + excursion
            _PREFILL_LINK_FREE_AT = done
        else:
            done = wave_ready
        prev = _PREFILL_REQ_DONE_AT.get(rid, 0.0)
        done = max(prev, done)
        _PREFILL_REQ_DONE_AT[rid] = done
        if tokens > 0:
            _PREFILL_REQ_SENT_TOKENS[rid] = (
                _PREFILL_REQ_SENT_TOKENS.get(rid, 0) + tokens
            )
        if extra > 0:
            _PREFILL_REQ_STATE_BYTES_SENT[rid] = (
                _PREFILL_REQ_STATE_BYTES_SENT.get(rid, 0) + extra
            )
        return done


def _resolve_prefill_bootstrap_host(
    bootstrap_port: int, bootstrap_host: Optional[str] = None
) -> str:
    if bootstrap_host and bootstrap_host not in ("", "0.0.0.0", "::"):
        return str(bootstrap_host)
    with _PREFILL_WAVE_LOCK:
        return _PREFILL_BOOTSTRAP_HOSTS.get(int(bootstrap_port), "127.0.0.1")


class _PrefillCompletionPublisher:
    """Asynchronous retry queue for Prefill room-completion POSTs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        # (host, port, room) -> (done_wall_s, enqueued_mono)
        self._pending: dict[tuple[str, int, int], tuple[float, float]] = {}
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

    def enqueue(self, host: str, port: int, room: int, done_wall_s: float) -> None:
        key = (str(host), int(port), int(room))
        with self._lock:
            self._pending[key] = (float(done_wall_s), time.monotonic())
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
        while True:
            with self._lock:
                snapshot = list(self._pending.items())
            if not snapshot:
                self._wakeup.clear()
                self._wakeup.wait(timeout=0.05)
                continue
            now_mono = time.monotonic()
            for key, (done_wall_s, enqueued_mono) in snapshot:
                host, port, room = key
                if _post_room_complete(host, port, room, done_wall_s, max_attempts=1):
                    with self._lock:
                        self._pending.pop(key, None)
                elif now_mono - enqueued_mono >= _PREFILL_PUBLISH_TIMEOUT_S:
                    logger.error(
                        "Dropping simulated PD completion for room=%s to %s:%s "
                        "after %.1fs of failed retries",
                        room,
                        host,
                        port,
                        now_mono - enqueued_mono,
                    )
                    with self._lock:
                        self._pending.pop(key, None)
            time.sleep(_PREFILL_PUBLISH_RETRY_S)


_PREFILL_COMPLETION_PUBLISHER = _PrefillCompletionPublisher()


def notify_blocking_prefill_complete(
    req,
    *,
    bytes_per_token: float,
    bootstrap_port: int,
    bootstrap_host: Optional[str] = None,
    now_wall_s: Optional[float] = None,
    state_bytes_per_request: int = 0,
    req_created_wall_s: Optional[float] = None,
) -> Optional[float]:
    """Finalize remaining/buffered KV waves and publish ``done_wall_s`` (with async retry)."""
    if not _is_blocking_mode():
        return None
    room = getattr(req, "bootstrap_room", None)
    if room is None or getattr(req, "_sim_pd_notified", False):
        return None

    rid = str(req.rid)
    done_wall_s = getattr(req, "_sim_pd_done_wall_s", None)
    if done_wall_s is None:
        now = time.time() if now_wall_s is None else float(now_wall_s)
        prompt_tokens = len(getattr(req, "origin_input_ids", ()) or ())
        created_s = (
            req_created_wall_s
            if req_created_wall_s is not None
            else getattr(req, "_sim_created_wall_s", None)
        )
        with _PREFILL_WAVE_LOCK:
            already_sent = _PREFILL_REQ_SENT_TOKENS.get(rid, 0)
            already_sent_state = _PREFILL_REQ_STATE_BYTES_SENT.get(rid, 0)
            has_buffered = (
                _PREFILL_REQ_BUFFERED_TOKENS.get(rid, 0) > 0
                or _PREFILL_REQ_BUFFERED_BYTES.get(rid, 0) > 0
            )
        rem_tokens = max(0, prompt_tokens - already_sent)
        rem_state_bytes = max(
            0, max(0, int(state_bytes_per_request)) - already_sent_state
        )
        if rem_tokens > 0 or rem_state_bytes > 0 or has_buffered:
            done_wall_s = record_blocking_prefill_wave(
                rid,
                num_tokens=rem_tokens,
                bytes_per_token=bytes_per_token,
                wave_ready_wall_s=now,
                wave_index=0 if (already_sent == 0 or has_buffered) else 1,
                extra_bytes=rem_state_bytes,
                req_created_wall_s=created_s,
                flush=True,
            )
        else:
            with _PREFILL_WAVE_LOCK:
                done_wall_s = max(now, _PREFILL_REQ_DONE_AT.get(rid, now))
        req._sim_pd_done_wall_s = float(done_wall_s)

    req._sim_pd_notified = True
    with _PREFILL_WAVE_LOCK:
        _PREFILL_REQ_DONE_AT.pop(rid, None)
        _PREFILL_REQ_SENT_TOKENS.pop(rid, None)
        _PREFILL_REQ_STATE_BYTES_SENT.pop(rid, None)
        _PREFILL_REQ_BUFFERED_TOKENS.pop(rid, None)
        _PREFILL_REQ_BUFFERED_BYTES.pop(rid, None)

    target_host = _resolve_prefill_bootstrap_host(
        int(bootstrap_port), bootstrap_host=bootstrap_host
    )
    delivered = _post_room_complete(
        target_host, int(bootstrap_port), int(room), float(done_wall_s), max_attempts=1
    )
    if not delivered:
        logger.warning(
            "Immediate simulated PD completion POST for room=%s (rid=%s) to %s:%s "
            "failed; retrying asynchronously in background",
            room,
            rid,
            target_host,
            bootstrap_port,
        )
        _PREFILL_COMPLETION_PUBLISHER.enqueue(
            target_host, int(bootstrap_port), int(room), float(done_wall_s)
        )
        return None
    return float(done_wall_s)


def _post_room_complete(
    host: str,
    port: int,
    room: int,
    done_wall_s: float,
    *,
    max_attempts: int = 3,
    retry_backoff_s: float = 0.02,
) -> bool:
    payload = json.dumps({"room": room, "done_wall_s": done_wall_s}).encode("utf-8")
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        conn = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            conn.request(
                "POST",
                "/sim_pd/complete",
                body=payload,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            body = resp.read()
            if 200 <= resp.status < 300:
                return True
            logger.warning(
                "Simulated PD completion POST for room=%s to %s:%s returned HTTP %s "
                "(attempt %d/%d): %s",
                room,
                host,
                port,
                resp.status,
                attempt + 1,
                attempts,
                body[:200],
            )
        except Exception as exc:
            logger.warning(
                "Failed to publish simulated PD completion for room=%s to %s:%s "
                "(attempt %d/%d): %s",
                room,
                host,
                port,
                attempt + 1,
                attempts,
                exc,
            )
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        if attempt + 1 < attempts and retry_backoff_s > 0:
            time.sleep(retry_backoff_s * (attempt + 1))
    return False


def _query_room_status(host: str, port: int, room: int) -> Optional[float]:
    conns: dict[tuple[str, int], http.client.HTTPConnection] = getattr(
        _DECODE_HTTP_LOCAL, "conns", None
    )
    if conns is None:
        conns = {}
        _DECODE_HTTP_LOCAL.conns = conns
    key = (host, int(port))
    for attempt in range(2):
        conn = conns.get(key)
        if conn is None:
            conn = http.client.HTTPConnection(host, int(port), timeout=0.5)
            conns[key] = conn
        try:
            conn.request("GET", f"/sim_pd/status?room={int(room)}")
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                return None
            data = json.loads(body.decode("utf-8"))
            if data.get("ready"):
                return float(data["done_wall_s"])
            return None
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            conns.pop(key, None)
            if attempt == 1:
                return None
    return None


def _query_rooms_status_batch(
    host: str,
    port: int,
    rooms: list[int],
    conns: dict[tuple[str, int], http.client.HTTPConnection],
) -> dict[int, float]:
    """Batch-query multiple rooms from ``_SimulationBootstrapServer`` over one HTTP GET."""
    if not rooms:
        return {}
    key = (host, int(port))
    ready_map: dict[int, float] = {}
    for start in range(0, len(rooms), _DECODE_BATCH_MAX_ROOMS):
        chunk = rooms[start : start + _DECODE_BATCH_MAX_ROOMS]
        query = ",".join(str(int(r)) for r in chunk)
        for attempt in range(2):
            conn = conns.get(key)
            if conn is None:
                conn = http.client.HTTPConnection(host, int(port), timeout=0.5)
                conns[key] = conn
            try:
                conn.request("GET", f"/sim_pd/status?rooms={query}")
                resp = conn.getresponse()
                body = resp.read()
                if resp.status != 200:
                    break
                data = json.loads(body.decode("utf-8"))
                ready = data.get("ready")
                if isinstance(ready, dict):
                    for r_str, done_val in ready.items():
                        ready_map[int(r_str)] = float(done_val)
                break
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                conns.pop(key, None)
                if attempt == 1:
                    break
    return ready_map


class _DecodeRoomPoller:
    """Background daemon poller so Decode's scheduler thread never blocks on HTTP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._pending: dict[tuple[str, int], set[int]] = {}
        self._ready: dict[tuple[str, int, int], float] = {}
        self._thread: Optional[threading.Thread] = None
        self._generation = 0

    def _ensure_started(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run,
            name="sim-pd-decode-poller",
            daemon=True,
        )
        self._thread.start()

    def register_and_check(self, host: str, port: int, room: int) -> Optional[float]:
        """Return cached ``done_wall_s`` or enqueue ``room`` for async background polling."""
        key = (str(host), int(port))
        room_i = int(room)
        ready_key = (key[0], key[1], room_i)
        with self._lock:
            done = self._ready.pop(ready_key, None)
            if done is not None:
                pending = self._pending.get(key)
                if pending is not None:
                    pending.discard(room_i)
                    if not pending:
                        self._pending.pop(key, None)
                return done
            was_empty = not self._pending
            self._pending.setdefault(key, set()).add(room_i)
            self._ensure_started()
            if was_empty:
                self._wakeup.set()
        return None

    def unregister(self, host: str, port: int, room: int) -> None:
        key = (str(host), int(port))
        room_i = int(room)
        with self._lock:
            self._ready.pop((key[0], key[1], room_i), None)
            pending = self._pending.get(key)
            if pending is not None:
                pending.discard(room_i)
                if not pending:
                    self._pending.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._pending.clear()
            self._ready.clear()
            self._wakeup.set()

    def _run(self) -> None:
        conns: dict[tuple[str, int], http.client.HTTPConnection] = {}
        last_gen = -1
        while True:
            with self._lock:
                gen = self._generation
                snapshot = [
                    (endpoint, list(rooms))
                    for endpoint, rooms in self._pending.items()
                    if rooms
                ]
            if gen != last_gen:
                for conn in conns.values():
                    try:
                        conn.close()
                    except Exception:
                        pass
                conns.clear()
                last_gen = gen
            if not snapshot:
                self._wakeup.clear()
                self._wakeup.wait(timeout=0.05)
                continue
            for (host, port), rooms in snapshot:
                ready_map = _query_rooms_status_batch(host, port, rooms, conns)
                if not ready_map:
                    continue
                with self._lock:
                    if self._generation != gen:
                        continue
                    pending = self._pending.get((host, port))
                    for room_i, done_val in ready_map.items():
                        if pending is not None and room_i in pending:
                            pending.discard(room_i)
                            if len(self._ready) > _DECODE_READY_CACHE_LIMIT:
                                for old_key in list(self._ready.keys())[:2500]:
                                    self._ready.pop(old_key, None)
                            self._ready[(host, port, room_i)] = done_val
                    if pending is not None and not pending:
                        self._pending.pop((host, port), None)
            time.sleep(_DECODE_POLL_INTERVAL_S)


_DECODE_ROOM_POLLER = _DecodeRoomPoller()


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _SimulationBootstrapServer:
    """Bootstrap server stub in OFFLINE mode; live HTTP room registry in BLOCKING mode."""

    def __init__(self, host: str = "127.0.0.1", port: Optional[int] = None, **kwargs):
        self._server: Optional[_ReusableThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._rooms: dict[int, float] = {}
        self._port: Optional[int] = None

        if not _is_blocking_mode() or port is None:
            return

        bind_host = "0.0.0.0" if host in ("0.0.0.0", "::", "") else host
        connect_host = "127.0.0.1" if bind_host in ("0.0.0.0", "::", "") else bind_host
        lock = self._lock
        rooms = self._rooms

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")
                    return
                if parsed.path != "/sim_pd/status":
                    self.send_response(404)
                    self.end_headers()
                    return
                qs = parse_qs(parsed.query)
                rooms_vals = qs.get("rooms")
                if rooms_vals:
                    try:
                        room_ids = [
                            int(tok)
                            for part in rooms_vals
                            for tok in part.split(",")
                            if tok.strip()
                        ]
                    except ValueError:
                        self.send_response(400)
                        self.end_headers()
                        return
                    with lock:
                        ready = {
                            str(rid): rooms[rid] for rid in room_ids if rid in rooms
                        }
                    body = json.dumps({"ready": ready}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                room_vals = qs.get("room")
                if not room_vals:
                    self.send_response(400)
                    self.end_headers()
                    return
                try:
                    room = int(room_vals[0])
                except ValueError:
                    self.send_response(400)
                    self.end_headers()
                    return
                with lock:
                    done = rooms.get(room)
                body = (
                    json.dumps({"ready": True, "done_wall_s": done})
                    if done is not None
                    else json.dumps({"ready": False})
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path != "/sim_pd/complete":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                room = int(data["room"])
                done_wall_s = float(data["done_wall_s"])
                with lock:
                    if len(rooms) > 10000:
                        # Evict oldest quarter to stay bounded across long runs.
                        for old_key in list(rooms.keys())[:2500]:
                            rooms.pop(old_key, None)
                    rooms[room] = done_wall_s
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._port = int(port)
        self._server = _ReusableThreadingHTTPServer((bind_host, self._port), _Handler)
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
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._port is not None:
            with _PREFILL_WAVE_LOCK:
                _PREFILL_BOOTSTRAP_HOSTS.pop(self._port, None)
            self._port = None


_TRANSPORT_HOOKS_INSTALLED = False


def install_transport_hooks():
    """Called only by the simulator entry point, before the scheduler is imported."""
    global _TRANSPORT_HOOKS_INSTALLED
    if _TRANSPORT_HOOKS_INSTALLED:
        return

    from sglang.srt.disaggregation import utils
    from sglang.srt.distributed.device_communicators import mooncake_transfer_engine

    original_get_kv_class = utils.get_kv_class
    original_init = mooncake_transfer_engine.maybe_init_shared_mooncake_transfer_engine
    fake_manager = original_get_kv_class(
        utils.TransferBackend.FAKE, utils.KVClassType.MANAGER
    )
    fake_sender = original_get_kv_class(
        utils.TransferBackend.FAKE, utils.KVClassType.SENDER
    )

    class SimulationKVManager(fake_manager):
        # The default early allocation has no deferred bootstrap state or room waiters.
        deferred_bootstrap = None

        def __init__(
            self, args, disaggregation_mode, server_args, is_mla_backend=False
        ):
            if server_args.disaggregation_decode_allocation_policy != "early":
                raise ValueError(
                    "PD simulation requires decode allocation policy 'early'"
                )
            self.is_mla_backend = bool(is_mla_backend)
            super().__init__(args, disaggregation_mode, server_args, is_mla_backend)

    class SimulationKVSender(fake_sender):
        def send(
            self,
            kv_indices,
            state_indices=None,
            num_kv_tokens=None,
            **kwargs,
        ):
            return super().send(
                kv_indices,
                state_indices=state_indices,
                num_kv_tokens=num_kv_tokens,
            )

    def simulated_kv_class(transfer_backend, class_type):
        if class_type == utils.KVClassType.BOOTSTRAP_SERVER:
            return _SimulationBootstrapServer
        if class_type == utils.KVClassType.MANAGER:
            return SimulationKVManager
        if class_type == utils.KVClassType.SENDER:
            return SimulationKVSender
        return original_get_kv_class(utils.TransferBackend.FAKE, class_type)

    def maybe_init_engine(*, gpu_id):
        from sglang.srt.runtime_context import get_disagg

        if get_disagg().disaggregation_mode in ("prefill", "decode"):
            return
        return original_init(gpu_id=gpu_id)

    utils.get_kv_class = simulated_kv_class
    mooncake_transfer_engine.maybe_init_shared_mooncake_transfer_engine = (
        maybe_init_engine
    )
    _TRANSPORT_HOOKS_INSTALLED = True


class C_PrefillBootstrapQueueHook(BaseHook):
    """Select FakeKVSender on a prefill instance."""

    HOOK_CLASS_NAME = "PrefillBootstrapQueue"
    HOOK_MODULE_NAME = "sglang.srt.disaggregation.prefill"
    REQUIRED = True

    @classmethod
    def hook(cls, target) -> None:
        original_create_sender = target.create_sender

        def wrapped_create_sender(self, req, *args, **kwargs):
            from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

            if getattr(req, "_sim_created_wall_s", None) is None:
                req._sim_created_wall_s = time.time()
            # Scoped to sender selection: the request keeps being scheduled.
            original_host = req.bootstrap_host
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            try:
                created = original_create_sender(self, req, *args, **kwargs)
            finally:
                req.bootstrap_host = original_host
            if req.disagg_kv_sender is not None:
                # Simulated queueing is not paced by the fake sender's wall clock.
                req.disagg_kv_sender.waiting_timeout = float("inf")
            return created

        target.create_sender = wrapped_create_sender


class C_DecodeReceiverHook(BaseHook):
    """Select FakeKVReceiver on a decode instance."""

    HOOK_CLASS_NAME = "DecodePreallocQueue"
    HOOK_MODULE_NAME = "sglang.srt.disaggregation.decode"
    REQUIRED = True

    @classmethod
    def hook(cls, target) -> None:
        original_add = target.add

        def wrapped_add(self, req, *args, **kwargs):
            from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

            # Preserve the real bootstrap peer for live BLOCKING 1P1D coordination
            # before selecting SGLang's FakeKVReceiver transport.
            if (
                req.bootstrap_host
                and req.bootstrap_host != FAKE_BOOTSTRAP_HOST
                and getattr(req, "bootstrap_port", None) is not None
            ):
                req._sim_bootstrap_host = req.bootstrap_host
                req._sim_bootstrap_port = int(req.bootstrap_port)
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            return original_add(self, req, *args, **kwargs)

        target.add = wrapped_add


class C_DecodeTransferQueueHook(BaseHook):
    """Gate fake KV completion on the simulator clock (OFFLINE or live BLOCKING)."""

    HOOK_CLASS_NAME = "DecodeTransferQueue"
    HOOK_MODULE_NAME = "sglang.srt.disaggregation.decode"
    REQUIRED = True

    @classmethod
    def hook(cls, target) -> None:
        original_poll_with_metadata_gate = target._poll_with_metadata_gate
        original_poll_with_staging = target._poll_with_staging

        def _gate_polls(polls, decode_reqs):
            from sglang.srt.disaggregation.base.conn import KVPoll

            blocking = _is_blocking_mode()
            now = time.time() if blocking else StateManager.get_global_clock()
            for index, (poll, decode_req) in enumerate(zip(polls, decode_reqs)):
                req = decode_req.req
                rid = req.rid
                done = StateManager.get_pending_transfer_completion(rid)

                if blocking:
                    sim_host = getattr(req, "_sim_bootstrap_host", None)
                    sim_port = getattr(req, "_sim_bootstrap_port", None)
                    room = getattr(req, "bootstrap_room", None)
                    # Handle terminal failure before registering so failed rooms
                    # never leak into the background poller.
                    if poll == KVPoll.Failed:
                        StateManager.clear_pending_transfer_completion(rid)
                        if sim_host and sim_port and room is not None:
                            _DECODE_ROOM_POLLER.unregister(sim_host, sim_port, room)
                        continue
                    if done is None and sim_host and sim_port and room is not None:
                        done = _DECODE_ROOM_POLLER.register_and_check(
                            sim_host, sim_port, room
                        )
                        if done is not None:
                            StateManager.set_pending_transfer_completion(rid, done)
                        else:
                            if poll == KVPoll.Success:
                                polls[index] = KVPoll.Transferring
                            continue
                    if poll == KVPoll.Success and done is not None and now < done:
                        polls[index] = KVPoll.Transferring
                    elif poll == KVPoll.Success:
                        StateManager.clear_pending_transfer_completion(rid)
                        if sim_host and sim_port and room is not None:
                            _DECODE_ROOM_POLLER.unregister(sim_host, sim_port, room)
                    continue

                if done is None:
                    # ReqList moves requests in directly; register the completion time on first poll.
                    custom = req.sampling_params.custom_params or {}
                    simulation = custom.get("simulation") or {}
                    done = max(
                        now,
                        float(simulation.get("created_time", now))
                        + float(simulation.get("kv_xfer_visible_s", 0.0)),
                    )
                    StateManager.set_pending_transfer_completion(rid, done)
                if poll == KVPoll.Success and done is not None and now < done:
                    polls[index] = KVPoll.Transferring
                elif poll in (KVPoll.Success, KVPoll.Failed):
                    StateManager.clear_pending_transfer_completion(rid)
            return polls

        # The polls follow the queue's DecodeRequests; iterating the queue
        # itself yields their Reqs.
        def wrapped_poll_with_metadata_gate(self):
            return _gate_polls(
                original_poll_with_metadata_gate(self), list(self.queue.items())
            )

        def wrapped_poll_with_staging(self):
            return _gate_polls(
                original_poll_with_staging(self), list(self.queue.items())
            )

        target._poll_with_metadata_gate = wrapped_poll_with_metadata_gate
        target._poll_with_staging = wrapped_poll_with_staging

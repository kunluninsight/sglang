"""Turn Prefill EXTEND chunks into KV transfer waves and schedule them.

Every chunk that finishes after the Decode bootstrap becomes one page-aligned
wave, as ``send_kv_chunk`` sends it. Waves of one request are serial; waves of
different requests share ``max_inflight_waves`` FIFO slots on their transfer
queue, and queues share the bandwidth of the nodes they send from and to.
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from typing import Hashable, Iterable, Mapping, Optional, Sequence

from sglang_simulator.simulation.sglang.kv_transfer import KVTransferEstimator

logger = logging.getLogger(__name__)

# A Mooncake transfer queue's worker sends one chunk at a time.
DEFAULT_MAX_INFLIGHT_WAVES = 1
# SGLANG_DISAGGREGATION_QUEUE_SIZE: each prefill rank shards its sends over this
# many queues by bootstrap room, so one decode instance can use every queue.
DEFAULT_TRANSFER_QUEUES = 4
_UINT64_MASK = (1 << 64) - 1


def room_transfer_queue(room: int, transfer_queues: int) -> int:
    """Mirror Mooncake's ``_mix_room_id(room) % len(transfer_queues)``."""
    mixed = (room + 0x9E3779B97F4A7C15) & _UINT64_MASK
    mixed = ((mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return (mixed ^ (mixed >> 31)) % transfer_queues


# State types that transfer one fixed-size slot per request on the final prefill wave.
_PER_REQUEST_STATE_TYPES = frozenset(
    {"mamba", "c128_state", "request_row", "qsa_pending"}
)
# Page-indexed state types whose transfer volume scales with full sequence pages.
_PER_PAGE_STATE_TYPES = frozenset(
    {
        "qsa_compressed",
        "dsa",
        "minimax_dense_kv",
        "minimax_index_k",
        "block_scale",
        "dsv4_c128",
    }
)
# Sliding-window page-indexed state types bounded by KVArgs.state_window_tails.
_WINDOW_STATE_TYPES = frozenset({"swa", "block_scale_swa"})


def extract_kv_layout(
    kv_args,
    chunked_prefill_size: Optional[int],
    kv_pool=None,
    *,
    draft_kv_ring=None,
    corrector_context=None,
) -> dict:
    """Extract token-linear KV, sliding-window, conditional, and fixed state sizes."""
    page_size = max(int(getattr(kv_args, "page_size", 1) or 1), 1)
    kv_page_bytes = sum(int(x) for x in (getattr(kv_args, "kv_item_lens", None) or ()))
    state_types = getattr(kv_args, "state_types", None) or ()
    state_item_lens = getattr(kv_args, "state_item_lens", None) or ()
    state_window_tails = getattr(kv_args, "state_window_tails", None) or ()

    per_page_state_bytes = 0
    per_request_state_bytes = 0
    window_states: list[dict] = []
    dsa_tail_states: list[dict] = []
    ring_states = []
    unmodeled_state_types: list[str] = []

    if len(state_types) != len(state_item_lens):
        message = f"KV_LAYOUT got {len(state_types)} state_types and {len(state_item_lens)} state_item_lens"
        if state_types and state_item_lens:
            raise ValueError(message)
        logger.warning("%s; ignoring incomplete state metadata", message)
        state_types = state_item_lens = ()

    for idx, (st, item_lens) in enumerate(
        zip(state_types, state_item_lens, strict=True)
    ):
        st_name = getattr(st, "value", str(st))
        entry_bytes = sum(int(x) for x in (item_lens or ()))
        if entry_bytes <= 0:
            continue
        if st_name in _PER_REQUEST_STATE_TYPES:
            per_request_state_bytes += entry_bytes
        elif st_name in _PER_PAGE_STATE_TYPES:
            per_page_state_bytes += entry_bytes
        elif st_name in _WINDOW_STATE_TYPES:
            tail = state_window_tails[idx] if idx < len(state_window_tails) else None
            window_states.append(
                {
                    "bytes_per_page": int(entry_bytes),
                    "window_tail_tokens": None if tail is None else int(tail),
                }
            )
        elif st_name in ("swa_ring", "draft_ring", "corrector_ring"):
            # Native transfer_rows returns row indices, not KV page indices.
            if st_name == "swa_ring":
                window = getattr(kv_pool, "unified_swa_window", None)
                if window is not None:
                    ring_states.append((entry_bytes, int(window), 1, 0))
                    continue
            else:
                ring = (
                    draft_kv_ring
                    if st_name == "draft_ring"
                    else getattr(corrector_context, "ring", None)
                )
                if ring is not None:
                    if ring.paged:
                        # A paged ring transmits its entire block, even on short prompts.
                        per_request_state_bytes += entry_bytes * ring.rows_per_req
                    else:
                        ring_states.append(
                            (
                                entry_bytes,
                                ring.window_left + 1,
                                ring.dcp_size,
                                ring.dcp_rank,
                            )
                        )
                    continue
            unmodeled_state_types.append(st_name)
            logger.warning("KV_LAYOUT missing ring metadata for %s; skipping", st_name)
        elif st_name == "dsa_tail":
            pool = kv_args if kv_pool is None else kv_pool
            if getattr(pool, "use_dsa", False):
                pool = getattr(pool, "full_kv_pool", pool)
            compressed = getattr(pool, "kpool_use_compress", None)
            if compressed is False:
                continue
            size = int(getattr(pool, "index_kpool", 0) or 0)
            extra = int(getattr(pool, "tail_extra_slots", 0) or 0)
            if compressed and size > 1 and extra >= 0:
                dsa_tail_states.append(
                    dict(
                        bytes_per_row=entry_bytes,
                        pool_size=size,
                        tail_size=size + extra,
                    )
                )
                continue
            unmodeled_state_types.append(st_name)
            logger.warning(
                "KV_LAYOUT cannot size conditional state type %r (%d bytes) without "
                "kpool_use_compress/index_kpool metadata; skipping",
                st_name,
                entry_bytes,
            )
        else:
            unmodeled_state_types.append(st_name)
            logger.warning(
                "KV_LAYOUT ignoring unmodeled KVArgs state type %r (%d bytes)",
                st_name,
                entry_bytes,
            )

    layout: dict = {
        "page_size": page_size,
        "bytes_per_token": (kv_page_bytes + per_page_state_bytes) / page_size,
        "chunked_prefill_size": chunked_prefill_size,
    }
    if per_request_state_bytes > 0:
        layout["state_bytes_per_request"] = int(per_request_state_bytes)
    if window_states:
        layout["window_states"] = window_states
    if ring_states:
        layout["ring_states"] = ring_states
    if dsa_tail_states:
        layout["dsa_tail_states"] = dsa_tail_states
    if unmodeled_state_types:
        layout["unmodeled_state_types"] = unmodeled_state_types
    return layout


def _normalize_window_states(
    raw: Optional[Sequence],
) -> tuple[tuple[int, Optional[int]], ...]:
    if not raw:
        return ()
    out: list[tuple[int, Optional[int]]] = []
    for item in raw:
        if isinstance(item, Mapping):
            bpp = int(item["bytes_per_page"])
            tail = item.get("window_tail_tokens")
            tail_int = None if tail is None else int(tail)
        else:
            bpp = int(item[0])
            tail_int = None if item[1] is None else int(item[1])
        if bpp > 0:
            out.append((bpp, tail_int))
    return tuple(out)


def _normalize_dsa_tail_states(
    raw: Optional[Sequence],
) -> tuple[tuple[int, int, int], ...]:
    if not raw:
        return ()
    out: list[tuple[int, int, int]] = []
    for item in raw:
        if isinstance(item, Mapping):
            bpr = int(item["bytes_per_row"])
            pool_size = int(item["pool_size"])
            tail_size = int(item.get("tail_size", pool_size))
        else:
            bpr, pool_size, tail_size = int(item[0]), int(item[1]), int(item[2])
        if bpr > 0 and pool_size > 1 and tail_size >= pool_size:
            out.append((bpr, pool_size, tail_size))
    return tuple(out)


def compute_request_state_bytes(spec, input_length: int) -> int:
    """Compute total non-linear state transfer bytes for one request of ``input_length``."""
    if spec is None or input_length <= 0:
        return 0
    if isinstance(spec, Mapping):
        page_size = max(int(spec.get("page_size", 1) or 1), 1)
        total = max(0, int(spec.get("state_bytes_per_request", 0) or 0))
        window_states = _normalize_window_states(spec.get("window_states"))
        ring_states = spec.get("ring_states", ())
        dsa_tail_states = _normalize_dsa_tail_states(spec.get("dsa_tail_states"))
    else:
        page_size = max(int(getattr(spec, "page_size", 1) or 1), 1)
        total = max(0, int(getattr(spec, "state_bytes_per_request", 0) or 0))
        window_states = _normalize_window_states(getattr(spec, "window_states", ()))
        ring_states = getattr(spec, "ring_states", ())
        dsa_tail_states = _normalize_dsa_tail_states(
            getattr(spec, "dsa_tail_states", ())
        )

    seq_len = int(input_length)
    end_page = -(-seq_len // page_size)
    for bytes_per_page, window_tail_tokens in window_states:
        if window_tail_tokens is None:
            pages = end_page
        elif window_tail_tokens <= 0:
            pages = 0
        else:
            # Match native static_kv_storage.resume_units: floor the window
            # start down to a page boundary and count pages up to ceil(seq_len).
            start_tok = max(0, seq_len - window_tail_tokens)
            start_page = start_tok // page_size
            pages = max(0, end_page - start_page)
        total += pages * bytes_per_page

    for bytes_per_row, window, size, rank in ring_states:
        # Non-local positions map to the DCP sink row and are not transferred.
        start = max(0, seq_len - window)
        first = start + (rank - start) % size
        total += bytes_per_row * len(range(first, seq_len, size))

    for bytes_per_row, pool_size, tail_size in dsa_tail_states:
        n_valid = int(input_length) % pool_size
        if n_valid > 0:
            total += round(bytes_per_row * n_valid / tail_size)

    return int(total)


@dataclass(frozen=True)
class WaveOptions:
    # kv_transfer_config.chunked_prefill=False forces one wave per request; it
    # cannot enable chunking that serving disabled.
    enabled: bool
    page_size: int
    bytes_per_token: float
    bootstrap_alpha_s: float = 0.0
    state_bytes_per_request: int = 0
    window_states: tuple[tuple[int, Optional[int]], ...] = ()
    dsa_tail_states: tuple[tuple[int, int, int], ...] = ()
    # (bytes per row, window in tokens, DCP size, DCP rank)
    ring_states: tuple[tuple[int, int, int, int], ...] = ()
    stages: tuple[WaveOptions, ...] = ()


def resolve_wave_options(
    kv_transfer_config: dict,
    *,
    chunked_prefill_size: Optional[int],
    page_size: int,
    bytes_per_token: float,
    state_bytes_per_request: int = 0,
    window_states: Optional[Sequence] = None,
    dsa_tail_states: Optional[Sequence] = None,
    ring_states: Optional[Sequence] = None,
    unmodeled_state_types: Optional[Sequence[str]] = None,
    stage_layouts: Optional[Sequence[dict]] = None,
) -> WaveOptions:
    del unmodeled_state_types  # Metadata only; logged in extract_kv_layout.
    serving_chunks = chunked_prefill_size is not None and chunked_prefill_size > 0
    bootstrap_alpha_s = float(kv_transfer_config.get("bootstrap_alpha_s", 0.0))
    if not math.isfinite(bootstrap_alpha_s) or bootstrap_alpha_s < 0:
        raise ValueError("bootstrap_alpha_s must be finite and non-negative")
    return WaveOptions(
        enabled=serving_chunks
        and bool(kv_transfer_config.get("chunked_prefill", True)),
        page_size=max(int(page_size), 1),
        bytes_per_token=float(bytes_per_token),
        bootstrap_alpha_s=bootstrap_alpha_s,
        state_bytes_per_request=max(int(state_bytes_per_request), 0),
        window_states=_normalize_window_states(window_states),
        dsa_tail_states=_normalize_dsa_tail_states(dsa_tail_states),
        ring_states=tuple(tuple(row) for row in ring_states or ()),
        stages=tuple(
            resolve_wave_options(kv_transfer_config, **layout)
            for layout in (stage_layouts or ())
        ),
    )


@dataclass(frozen=True)
class PrefillChunk:
    """A finished EXTEND, or a device-cached prefix sent ahead of a forward.

    The KV of prompt positions ``[0, extend_end)`` exists at ``t``; the last
    chunk of a request finishes its prefill.
    """

    t: float
    extend_end: int


@dataclass(frozen=True)
class Wave:
    req_id: str
    wave_index: int
    emit: float
    tokens: int
    nbytes: int


@dataclass(frozen=True)
class RequestWaves:
    req_id: str
    waves: Sequence[Wave]
    prefill_end: float
    # The nodes the KV leaves and enters; queues through one node share it.
    src: Hashable = None
    dst: Hashable = None


@dataclass(frozen=True)
class ScheduledTransfer:
    req_id: str
    first_start: float
    last_done: float
    service_s: float
    excursion_s: float
    visible_s: float
    wave_tokens: list[int]

    @property
    def send_s(self) -> float:
        return self.service_s + self.excursion_s

    def as_stats(self) -> dict:
        return {
            "kv_xfer_visible_s": self.visible_s,
            "kv_xfer_n_waves": len(self.wave_tokens),
            "kv_xfer_service_s": self.service_s,
            "kv_xfer_excursion_s": self.excursion_s,
            "kv_xfer_send_s": self.send_s,
            "kv_xfer_wave_tokens": list(self.wave_tokens),
        }


def page_aligned_wave_nbytes(
    tokens: int,
    *,
    page_size: int,
    bytes_per_token: float,
    extra_bytes: int = 0,
) -> int:
    """Compute whole-page-aligned byte size for one KV wave plus non-linear state."""
    p = max(int(page_size), 1)
    tok = max(0, int(tokens))
    pages = -(-tok // p) if tok > 0 else 0
    return round(pages * p * float(bytes_per_token)) + max(0, int(extra_bytes))


@dataclass
class WaveCursor:
    """Track the transmitted prefix. Every input boundary is cumulative."""

    sent: int = 0
    count: int = 0

    def advance(
        self,
        req_id: str,
        chunk: PrefillChunk,
        *,
        input_length: int,
        created_time: float,
        options: WaveOptions,
        final: bool,
    ) -> Optional[Wave]:
        bootstrap_done = created_time + options.bootstrap_alpha_s
        if final:
            end = input_length
        else:
            if not options.enabled or chunk.t < bootstrap_done:
                return None
            filled = min(input_length, chunk.extend_end)
            end = filled - filled % options.page_size
            if end <= self.sent:
                return None
            # Keep the last page and final state in one send on a full cache hit.
            if end == input_length and any(
                compute_request_state_bytes(stage, input_length)
                for stage in options.stages or (options,)
            ):
                return None
        tokens = end - self.sent
        size = max(
            page_aligned_wave_nbytes(
                tokens,
                page_size=stage.page_size,
                bytes_per_token=stage.bytes_per_token,
                extra_bytes=compute_request_state_bytes(stage, input_length)
                if final
                else 0,
            )
            for stage in options.stages or (options,)
        )
        if not size:
            return None
        result = Wave(req_id, self.count, max(chunk.t, bootstrap_done), tokens, size)
        self.sent = end
        self.count += 1
        return result


def waves_from_chunks(
    chunks: Sequence[PrefillChunk],
    *,
    req_id: str,
    created_time: float,
    input_length: int,
    options: WaveOptions,
) -> list[Wave]:
    """Replay the same chunk boundaries used by a direct Prefill worker."""
    if input_length <= 0:
        return []
    cursor = WaveCursor()
    waves = []
    for i, chunk in enumerate(chunks):
        wave = cursor.advance(
            req_id,
            chunk,
            input_length=input_length,
            created_time=created_time,
            options=options,
            final=i == len(chunks) - 1,
        )
        if wave is not None:
            waves.append(wave)
    return waves


@dataclass
class _InFlight:
    queue: Hashable
    item: RequestWaves
    index: int
    start: float
    data_start: float
    service: float
    excursion: float
    # Transfer time still to go (bytes and excursion) at the unshared rate.
    work: float
    shared: bool = False


def schedule_transfers(
    queues: Mapping[Hashable, Iterable[RequestWaves]],
    estimator: KVTransferEstimator,
    *,
    max_inflight_waves: int = DEFAULT_MAX_INFLIGHT_WAVES,
    visible_scale: float = 1.0,
) -> dict[str, ScheduledTransfer]:
    """Schedule waves on every transfer queue at once.

    Each queue admits the next wave of each request FIFO into
    ``max_inflight_waves`` slots, at the single-flow rate a profile is fitted
    at. While n queues move data out of a wave's ``src`` node, or into its
    ``dst`` node, the wave advances at 1/n of that rate; only the per-send alpha
    is not stretched. ``visible_scale`` scales only the wait Decode observes.
    """
    if max_inflight_waves < 1:
        raise ValueError("max_inflight_waves must be >= 1")
    if not 0.0 <= visible_scale <= 1.0:
        raise ValueError("visible_scale must be between 0 and 1")

    alpha = estimator.est_service_dur(0)
    by_id: dict[str, RequestWaves] = {}
    waiting: dict[Hashable, list[tuple[float, str, int]]] = {}
    for queue, requests in queues.items():
        heap = waiting.setdefault(queue, [])
        for item in requests:
            by_id[item.req_id] = item
            if item.waves:
                heap.append((item.waves[0].emit, item.req_id, 0))
        heapq.heapify(heap)
    free = {queue: max_inflight_waves for queue in waiting}
    in_flight: list[_InFlight] = []
    placed: dict[str, list[tuple[float, float, float, float]]] = {}
    now = min((heap[0][0] for heap in waiting.values() if heap), default=0.0)

    def rates() -> list[float]:
        moving = [f for f in in_flight if f.data_start <= now]
        senders: dict[Hashable, set] = {}
        receivers: dict[Hashable, set] = {}
        for f in moving:
            senders.setdefault(f.item.src, set()).add(f.queue)
            receivers.setdefault(f.item.dst, set()).add(f.queue)
        return [
            1.0 / max(len(senders[f.item.src]), len(receivers[f.item.dst]))
            if f.data_start <= now
            else 0.0
            for f in in_flight
        ]

    while in_flight or any(waiting.values()):
        for queue, heap in waiting.items():
            while free[queue] and heap and heap[0][0] <= now:
                _, req_id, index = heapq.heappop(heap)
                item = by_id[req_id]
                wave = item.waves[index]
                service = estimator.est_service_dur(wave.nbytes)
                excursion = estimator.est_excursion(
                    wave.nbytes, req_id=req_id, wave_index=wave.wave_index
                )
                work = service - alpha + excursion
                if not math.isfinite(now + alpha) or not math.isfinite(
                    now + alpha + work
                ):
                    raise ValueError(
                        f"Non-finite KV transfer time for request {req_id!r}; check the network profile"
                    )
                in_flight.append(
                    _InFlight(
                        queue=queue,
                        item=item,
                        index=index,
                        start=now,
                        data_start=now + alpha,
                        service=service,
                        excursion=excursion,
                        work=work,
                    )
                )
                free[queue] -= 1

        rate = rates()
        ends = []
        for f, r in zip(in_flight, rate):
            if r == 0.0:
                ends.append(f.data_start)
            elif not f.shared and r == 1.0:
                ends.append(f.start + f.service + f.excursion)
            else:
                ends.append(now + f.work / r)
        candidates = ends + [
            heap[0][0] for queue, heap in waiting.items() if heap and free[queue]
        ]
        step = min(t for t in candidates if t >= now)

        for f, r in zip(in_flight, rate):
            if r:
                f.work = max(0.0, f.work - r * (step - now))
                f.shared |= r < 1.0
        now = step

        finished = [f for f, r, end in zip(in_flight, rate, ends) if r and end <= now]
        for f in finished:
            in_flight.remove(f)
            free[f.queue] += 1
            done = now
            service = done - f.start - f.excursion if f.shared else f.service
            placed.setdefault(f.item.req_id, []).append(
                (f.start, done, service, f.excursion)
            )
            if f.index + 1 < len(f.item.waves):
                release = max(f.item.waves[f.index + 1].emit, done)
                heapq.heappush(waiting[f.queue], (release, f.item.req_id, f.index + 1))

    scheduled = {}
    for req_id, intervals in placed.items():
        item = by_id[req_id]
        last_done = intervals[-1][1]
        scheduled[req_id] = ScheduledTransfer(
            req_id=req_id,
            first_start=intervals[0][0],
            last_done=last_done,
            service_s=math.fsum(interval[2] for interval in intervals),
            excursion_s=math.fsum(interval[3] for interval in intervals),
            visible_s=max(0.0, last_done - item.prefill_end) * visible_scale,
            wave_tokens=[wave.tokens for wave in item.waves],
        )
    return scheduled


@dataclass(frozen=True)
class KVTransferPlan:
    transfers: dict[str, ScheduledTransfer]
    estimator: KVTransferEstimator
    num_queues: int


def plan_kv_transfers(
    prefill_stats: Mapping[str, dict],
    routes: Mapping[str, tuple[int, int]],
    kv_layouts: Sequence[Optional[dict]],
    config: dict,
    *,
    rooms: Mapping[str, int],
    accelerator_bandwidth: Optional[float] = None,
) -> KVTransferPlan:
    """Schedule the KV waves of every routed request after the Prefill pass.

    A request uses queue ``room_transfer_queue(rooms[req_id], transfer_queues)``
    of its prefill instance. Queues share node bandwidth across decode instances,
    so no single instance can compute its own transfers.
    """
    transfer_queues = int(config.get("transfer_queues", DEFAULT_TRANSFER_QUEUES))
    if transfer_queues < 1:
        raise ValueError("kv_transfer_config.transfer_queues must be >= 1")
    estimator = KVTransferEstimator(config, accelerator_bandwidth)

    options: dict[int, WaveOptions] = {}
    queues: dict[tuple[int, int], list[RequestWaves]] = {}
    for req_id, (p_index, d_index) in routes.items():
        stat = prefill_stats.get(req_id)
        if stat is None:
            continue
        if p_index not in options:
            layout = kv_layouts[p_index]
            if (
                not layout
                or not math.isfinite(layout["bytes_per_token"])
                or layout["bytes_per_token"] < 0
                or (
                    layout["bytes_per_token"] == 0
                    and not any(
                        layout.get(key)
                        for key in (
                            "state_bytes_per_request",
                            "window_states",
                            "dsa_tail_states",
                            "ring_states",
                            "stage_layouts",
                        )
                    )
                )
            ):
                raise RuntimeError(
                    f"Prefill instance {p_index} reported no KV cache layout, "
                    f"so KV transfers cannot be sized: {layout!r}"
                )
            options[p_index] = resolve_wave_options(config, **layout)
        waves = waves_from_chunks(
            [PrefillChunk(**chunk) for chunk in stat["kv_prefill_chunks"]],
            req_id=req_id,
            created_time=stat["created_time"],
            input_length=stat["input_length"],
            options=options[p_index],
        )
        if waves:
            queue = room_transfer_queue(rooms[req_id], transfer_queues)
            queues.setdefault((p_index, queue), []).append(
                RequestWaves(
                    req_id=req_id,
                    waves=waves,
                    prefill_end=stat["last_event_time"],
                    src=p_index,
                    dst=d_index,
                )
            )

    transfers = schedule_transfers(
        queues,
        estimator,
        max_inflight_waves=config.get("max_inflight_waves", DEFAULT_MAX_INFLIGHT_WAVES),
        visible_scale=config.get("visible_scale", 1.0),
    )
    return KVTransferPlan(transfers, estimator, len(queues))

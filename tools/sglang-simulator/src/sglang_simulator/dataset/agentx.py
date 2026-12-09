"""Loader and closed-loop multi-turn replay utilities for AgentX datasets.

Supports both AgentX dataset formats used in SGLang/InferenceX benchmarking:

1. **Weka Trace** (SemiAnalysis / NVIDIA InferenceX ``agentx_harness``):
   Per-trajectory JSON files containing ``block_size`` (typically 64),
   ``hash_id_scope`` (``"local"`` or ``"global"``), root ``requests`` with
   ``in``, ``out``, ``hash_ids``, ``t``, ``api_time``, ``think_time``, and
   nested ``type: "subagent"`` entries.
2. **Tokenized Multi-Turn JSON** (AppWorld / Pareto ``main_qwen_fit_tokenized``):
   A JSON document containing ``sessions[].turns[]`` with pre-tokenized
   ``input_ids`` and ``max_tokens``.

For Weka traces, ``synthesize_hash_block_tokens`` maps each ``(scope, hash_id)``
deterministically to ``block_size`` non-special token IDs so shared prefix hash
sequences produce bit-identical token prefixes for RadixCache / Mamba hybrid
cache simulation while preventing false cross-session collisions when
``hash_id_scope == "local"``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence


@dataclass
class AgentXTurn:
    """One turn within an AgentX multi-turn session."""

    turn_idx: int
    input_ids: list[int]
    prompt_tokens: int
    output_tokens: int
    think_time_s: float = 0.0
    recorded_t_s: float = 0.0
    recorded_api_time_s: float = 0.0
    stream_id: str = "root"
    is_warmup: bool = False
    lcp_with_prev: Optional[int] = None


@dataclass
class AgentXSession:
    """One closed-loop AgentX session (with optional warmup priming turn)."""

    session_id: str
    turns: list[AgentXTurn] = field(default_factory=list)
    warmup_turn: Optional[AgentXTurn] = None
    source_format: str = "weka"
    block_size: int = 64
    metadata: dict[str, Any] = field(default_factory=dict)


def synthesize_hash_block_tokens(
    scope_key: str,
    hash_ids: Sequence[int],
    input_len: int,
    *,
    block_size: int = 64,
    turn_salt: int = 0,
    vocab_offset: int = 1000,
    vocab_span: int = 100000,
) -> list[int]:
    """Synthesize deterministic token IDs preserving exact block-prefix sharing.

    Two turns sharing the same ``(scope_key, hash_ids[:k])`` produce identical
    first ``k * block_size`` tokens. Trailing tokens beyond full hash blocks use
    ``turn_salt`` so distinct turns do not accidentally extend prefix matches.
    """
    if input_len < 0:
        raise ValueError(f"input_len must be non-negative, got {input_len}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    tokens: list[int] = []
    full_blocks = min(len(hash_ids), input_len // block_size)
    for block_idx in range(full_blocks):
        hid = hash_ids[block_idx]
        digest = hashlib.blake2b(
            f"{scope_key}:{hid}".encode("utf-8"), digest_size=8
        ).digest()
        seed = int.from_bytes(digest, "little")
        # Generate block_size deterministic tokens via a fast LCG in safe vocab range.
        x = seed
        for _ in range(block_size):
            x = (x * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            tokens.append(vocab_offset + (x % vocab_span))

    rem = input_len - len(tokens)
    if rem > 0:
        tail_hid = hash_ids[full_blocks] if full_blocks < len(hash_ids) else -1
        digest = hashlib.blake2b(
            f"{scope_key}:tail:{turn_salt}:{tail_hid}".encode("utf-8"), digest_size=8
        ).digest()
        x = int.from_bytes(digest, "little")
        for _ in range(rem):
            x = (x * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            tokens.append(vocab_offset + (x % vocab_span))

    return tokens


def _flatten_weka_requests(
    entries: Sequence[dict[str, Any]],
    *,
    include_subagents: bool = True,
    stream_prefix: str = "root",
) -> list[dict[str, Any]]:
    """Flatten root requests and (optionally) nested subagent request lists."""
    flat: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("type") == "subagent":
            if not include_subagents:
                continue
            sub_id = str(entry.get("agent_id") or f"sub_{len(flat)}")
            sub_reqs = entry.get("requests") or []
            flat.extend(
                _flatten_weka_requests(
                    sub_reqs,
                    include_subagents=include_subagents,
                    stream_prefix=f"{stream_prefix}/{sub_id}",
                )
            )
            continue
        if "in" not in entry:
            continue
        copied = dict(entry)
        copied["_stream_id"] = stream_prefix
        flat.append(copied)
    flat.sort(key=lambda item: float(item.get("t", 0.0)))
    return flat


def load_agentx_weka(
    path: str | Path,
    *,
    max_sessions: Optional[int] = None,
    window_starts_ms: Optional[dict[str, float]] = None,
    start_ratio: Optional[float] = None,
    max_turns_per_session: Optional[int] = None,
    max_context_length: Optional[int] = None,
    max_output_tokens: Optional[int] = None,
    include_subagents: bool = True,
    emit_warmup_turn: bool = True,
    think_time_cap_s: float = 300.0,
    think_time_scale: float = 1.0,
    vocab_offset: int = 1000,
    vocab_span: int = 100000,
) -> list[AgentXSession]:
    """Load AgentX Weka trajectory JSON file(s) into ``AgentXSession`` objects.

    Args:
        path: Single trajectory ``.json`` file or directory of trajectory files.
        max_sessions: Optional cap on number of trajectories loaded (sorted by name).
        window_starts_ms: Optional map ``{trace_id: start_ms}`` (e.g. from
            ``WINDOWS-C179.json``) defining each trajectory's profiling boundary ``t*``.
        start_ratio: Optional fraction in ``[0, 1]`` of trajectory duration used as
            ``t*`` when ``window_starts_ms`` is not provided.
        max_turns_per_session: Optional cap on profiling turns retained per session.
        max_context_length: Optional filter dropping turns whose ``in + out`` exceeds
            this context limit.
        max_output_tokens: Optional cap on per-turn ``output_tokens``.
        include_subagents: Whether to expand nested ``type == "subagent"`` entries.
        emit_warmup_turn: If True and ``t*`` skips earlier turns, attach the last
            turn prior to ``t*`` as ``session.warmup_turn`` to prime server KV cache.
        think_time_cap_s: Maximum inter-turn think time in seconds (default 300s).
        think_time_scale: Multiplicative scale applied to think times (0.0 disables).
    """
    src = Path(path)
    if src.is_file():
        files = [src]
    elif src.is_dir():
        files = sorted(src.glob("*.json"))
    else:
        raise FileNotFoundError(f"AgentX Weka path not found: {path}")

    if max_sessions is not None:
        files = files[:max_sessions]

    sessions: list[AgentXSession] = []
    for fp in files:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        trace_id = str(raw.get("id") or fp.stem)
        block_size = int(raw.get("block_size", 64))
        scope = str(raw.get("hash_id_scope", "local"))
        scope_key = trace_id if scope == "local" else "global"

        reqs = _flatten_weka_requests(
            raw.get("requests") or [], include_subagents=include_subagents
        )
        if not reqs:
            continue

        # Determine profiling boundary t* in seconds.
        t_min = float(reqs[0].get("t", 0.0))
        t_max = float(reqs[-1].get("t", t_min))
        t_star: Optional[float] = None
        if window_starts_ms is not None and trace_id in window_starts_ms:
            t_star = float(window_starts_ms[trace_id]) / 1000.0
        elif start_ratio is not None:
            t_star = t_min + (t_max - t_min) * float(start_ratio)

        def _make_turn(req: dict[str, Any], turn_idx: int, is_warmup: bool) -> Optional[AgentXTurn]:
            in_len = int(req["in"])
            out_len = max(1, int(req.get("out", 1)))
            if max_output_tokens is not None:
                out_len = min(out_len, int(max_output_tokens))
            if max_context_length is not None and (in_len + out_len) > max_context_length:
                return None
            raw_think = req.get("think_time")
            think_s = 0.0 if raw_think is None else max(0.0, float(raw_think))
            if think_time_cap_s is not None:
                think_s = min(think_s, float(think_time_cap_s))
            think_s *= float(think_time_scale)
            input_ids = synthesize_hash_block_tokens(
                scope_key,
                req.get("hash_ids") or [],
                in_len,
                block_size=block_size,
                turn_salt=turn_idx,
                vocab_offset=vocab_offset,
                vocab_span=vocab_span,
            )
            return AgentXTurn(
                turn_idx=turn_idx,
                input_ids=input_ids,
                prompt_tokens=in_len,
                output_tokens=out_len,
                think_time_s=0.0 if is_warmup else think_s,
                recorded_t_s=float(req.get("t", 0.0)),
                recorded_api_time_s=float(req.get("api_time", 0.0)),
                stream_id=str(req.get("_stream_id", "root")),
                is_warmup=is_warmup,
            )

        warmup_turn: Optional[AgentXTurn] = None
        profile_reqs = reqs
        if t_star is not None:
            before = [r for r in reqs if float(r.get("t", 0.0)) < t_star]
            after = [r for r in reqs if float(r.get("t", 0.0)) >= t_star]
            if emit_warmup_turn and before:
                warmup_turn = _make_turn(before[-1], turn_idx=-1, is_warmup=True)
            profile_reqs = after

        turns: list[AgentXTurn] = []
        for idx, req in enumerate(profile_reqs):
            turn = _make_turn(req, turn_idx=idx, is_warmup=False)
            if turn is None:
                continue
            turns.append(turn)
            if max_turns_per_session is not None and len(turns) >= max_turns_per_session:
                break

        if not turns:
            continue
        # First profiled turn fires immediately unless warmup precedes it.
        if warmup_turn is None and turns:
            turns[0].think_time_s = 0.0

        sessions.append(
            AgentXSession(
                session_id=trace_id,
                turns=turns,
                warmup_turn=warmup_turn,
                source_format="weka",
                block_size=block_size,
                metadata={
                    "hash_id_scope": scope,
                    "t_star_s": t_star,
                    "total_source_requests": len(reqs),
                },
            )
        )
    return sessions


def load_agentx_tokenized(
    path: str | Path,
    *,
    max_sessions: Optional[int] = None,
    max_turns_per_session: Optional[int] = None,
    max_output_tokens: Optional[int] = None,
) -> list[AgentXSession]:
    """Load pre-tokenized AgentX JSON (e.g. ``main_qwen_fit_tokenized.json``)."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"AgentX tokenized dataset not found: {path}")
    data = json.loads(src.read_text(encoding="utf-8"))
    raw_sessions = data.get("sessions") if isinstance(data, dict) else data
    if not isinstance(raw_sessions, list):
        raise ValueError(f"Unexpected AgentX tokenized schema in {path}")
    if max_sessions is not None:
        raw_sessions = raw_sessions[:max_sessions]

    sessions: list[AgentXSession] = []
    for s_idx, raw_sess in enumerate(raw_sessions):
        sid = str(raw_sess.get("session_id") or f"session_{s_idx:03d}")
        raw_turns = raw_sess.get("turns") or []
        if max_turns_per_session is not None:
            raw_turns = raw_turns[:max_turns_per_session]
        turns: list[AgentXTurn] = []
        for t_idx, raw_turn in enumerate(raw_turns):
            ids = list(raw_turn["input_ids"])
            out_len = max(
                1,
                int(
                    raw_turn.get("max_tokens")
                    or raw_turn.get("output_len")
                    or raw_turn.get("completion_tokens")
                    or 1
                ),
            )
            if max_output_tokens is not None:
                out_len = min(out_len, int(max_output_tokens))
            turns.append(
                AgentXTurn(
                    turn_idx=int(raw_turn.get("turn_idx", t_idx)),
                    input_ids=ids,
                    prompt_tokens=int(raw_turn.get("prompt_tokens", len(ids))),
                    output_tokens=out_len,
                    think_time_s=float(raw_turn.get("think_time_s", 0.0)),
                    lcp_with_prev=raw_turn.get("lcp_with_prev_turn"),
                )
            )
        if turns:
            sessions.append(
                AgentXSession(
                    session_id=sid,
                    turns=turns,
                    source_format="tokenized",
                    metadata={
                        "theoretical_session_lcp_hit_rate": (
                            data.get("theoretical_session_lcp_hit_rate")
                            if isinstance(data, dict)
                            else None
                        )
                    },
                )
            )
    return sessions


def export_agentx_to_autobench_jsonl(
    sessions: Sequence[AgentXSession],
    out_path: str | Path,
    *,
    include_warmup: bool = False,
    stagger_session_ms: float = 0.0,
) -> int:
    """Export AgentX sessions to timestamped Autobench JSONL (open-loop approx).

    Note: Flattening to open-loop JSONL removes closed-loop turn dependencies
    and server-latency feedback; use ``replay_agentx_sessions`` for exact
    closed-loop AgentX validation.
    """
    rows: list[tuple[float, dict[str, Any]]] = []
    for s_idx, sess in enumerate(sessions):
        t_ms = s_idx * float(stagger_session_ms)
        seq = ([sess.warmup_turn] if include_warmup and sess.warmup_turn else []) + list(
            sess.turns
        )
        for turn in seq:
            t_ms += turn.think_time_s * 1000.0
            rows.append(
                (
                    t_ms,
                    {
                        "prompt": turn.input_ids,
                        "prompt_len": turn.prompt_tokens,
                        "output_len": turn.output_tokens,
                        "timestamp": round(t_ms, 3),
                        "routing_key": sess.session_id,
                    },
                )
            )
            t_ms += max(1.0, turn.recorded_api_time_s * 1000.0)
    rows.sort(key=lambda pair: pair[0])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for _, row in rows:
            fh.write(json.dumps(row) + "\n")
    return len(rows)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _check_generate_event_for_error(evt: dict[str, Any], *, role: str) -> None:
    """Raise immediately on inline SSE error payloads or aborted generations."""
    if evt.get("error") is not None:
        raise RuntimeError(f"{role} /generate stream error: {evt['error']}")
    meta = evt.get("meta_info") or {}
    finish_reason = meta.get("finish_reason")
    if isinstance(finish_reason, dict) and finish_reason.get("type") == "abort":
        raise RuntimeError(
            f"{role} /generate aborted: {finish_reason.get('message') or finish_reason}"
        )
    if finish_reason == "abort":
        raise RuntimeError(f"{role} /generate aborted")


def _validate_stream_completion(
    *,
    role: str,
    saw_done: bool,
    comp_tokens: int,
    expected_output_tokens: int,
    first_tok_t: Optional[float],
    last_meta: dict[str, Any],
) -> None:
    """Verify SSE stream ended cleanly and generated the fixed target length."""
    if not saw_done and last_meta.get("finish_reason") is None:
        raise RuntimeError(
            f"{role} /generate stream ended before [DONE] "
            f"(got {comp_tokens}/{expected_output_tokens} completion tokens)"
        )
    if expected_output_tokens > 0 and (comp_tokens == 0 or first_tok_t is None):
        raise RuntimeError(
            f"{role} /generate produced 0 completion tokens "
            f"(expected {expected_output_tokens})"
        )
    if expected_output_tokens > 0 and comp_tokens < expected_output_tokens:
        raise RuntimeError(
            f"{role} /generate returned truncated output: "
            f"{comp_tokens}/{expected_output_tokens} completion tokens"
        )


async def _flush_server_cache(
    http_session: Any,
    url: str,
    *,
    role: str,
    admin_api_key: Optional[str] = None,
    max_attempts: int = 10,
    retry_delay_s: float = 0.3,
) -> None:
    """Flush server radix cache, failing fast on auth errors and raising on exhaustion."""
    headers = {"Authorization": f"Bearer {admin_api_key}"} if admin_api_key else None
    last_status: Optional[int] = None
    last_body = ""
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        async with http_session.post(
            f"{url.rstrip('/')}/flush_cache",
            headers=headers,
        ) as resp:
            if resp.status == 200:
                return
            last_status = resp.status
            last_body = (await resp.text())[:300]
            if resp.status in (401, 403):
                raise RuntimeError(
                    f"Failed to flush cache on {role} ({url}): "
                    f"HTTP {resp.status} unauthorized: {last_body}"
                )
        if attempt + 1 < attempts:
            await asyncio.sleep(retry_delay_s)
    raise RuntimeError(
        f"Failed to flush cache on {role} ({url}) after {attempts} attempts "
        f"(last HTTP {last_status}): {last_body}"
    )


async def _send_generate_stream(
    http_session: Any,
    base_url: str,
    turn: AgentXTurn,
    *,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Send one turn to SGLang ``/generate`` (streaming) and measure TTFT/TPOT/ITL."""
    payload = {
        "input_ids": turn.input_ids,
        "stream": True,
        "sampling_params": {
            "max_new_tokens": turn.output_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
        },
    }
    t0 = time.monotonic()
    first_tok_t: Optional[float] = None
    last_tok_t: Optional[float] = None
    prev_out_tokens = 0
    itls_ms: list[float] = []
    last_meta: dict[str, Any] = {}
    saw_done = False

    buf = b""
    async with http_session.post(
        f"{base_url.rstrip('/')}/generate",
        json=payload,
        timeout=timeout_s,
    ) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"/generate failed ({resp.status}): {body[:300]}")
        async for chunk in resp.content.iter_any():
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.rstrip(b"\r")
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                if raw == b"[DONE]":
                    saw_done = True
                    continue
                now = time.monotonic()
                evt = json.loads(raw)
                _check_generate_event_for_error(evt, role="server")
                meta = evt.get("meta_info") or {}
                if meta:
                    last_meta = meta
                cur_out = int(meta.get("completion_tokens", 0))
                if cur_out > prev_out_tokens:
                    if first_tok_t is None:
                        first_tok_t = now
                    elif last_tok_t is not None:
                        delta_tok = cur_out - prev_out_tokens
                        itls_ms.append((now - last_tok_t) * 1000.0 / delta_tok)
                    last_tok_t = now
                    prev_out_tokens = cur_out

    t_end = time.monotonic()
    comp_tokens = int(last_meta.get("completion_tokens", prev_out_tokens))
    _validate_stream_completion(
        role="server",
        saw_done=saw_done,
        comp_tokens=comp_tokens,
        expected_output_tokens=turn.output_tokens,
        first_tok_t=first_tok_t,
        last_meta=last_meta,
    )
    if first_tok_t is None:
        first_tok_t = t_end
    ttft_ms = (first_tok_t - t0) * 1000.0
    e2e_ms = (t_end - t0) * 1000.0
    prompt_tokens = int(last_meta.get("prompt_tokens", turn.prompt_tokens))
    cached_tokens = int(last_meta.get("cached_tokens", 0))
    tpot_ms = (
        (e2e_ms - ttft_ms) / max(1, comp_tokens - 1) if comp_tokens > 1 else 0.0
    )
    return {
        "turn_idx": turn.turn_idx,
        "stream_id": turn.stream_id,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": comp_tokens,
        "expected_output_tokens": turn.output_tokens,
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "tpot_ms": tpot_ms,
        "mean_itl_ms": statistics.mean(itls_ms) if itls_ms else 0.0,
        "think_time_s": turn.think_time_s,
    }


async def replay_agentx_sessions(
    base_url: str,
    sessions: Sequence[AgentXSession],
    *,
    concurrency: int = 8,
    flush_cache_before: bool = True,
    admin_api_key: Optional[str] = None,
    run_warmup_phase: bool = True,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Run closed-loop multi-turn AgentX replay against a real or simulated server.

    Mirrors ``agentx_harness`` semantics:
    1. Optionally flushes server KV cache.
    2. Runs the ``WARMUP`` priming phase (all ``session.warmup_turn`` entries)
       and waits for every priming turn to complete before starting the
       ``PROFILING`` timer.
    3. Runs up to ``concurrency`` sessions in parallel; within each session,
       turns execute strictly sequentially with ``asyncio.sleep(think_time_s)``.
    """
    import aiohttp

    # Avoid reusing sockets right at uvicorn's default 5s keep-alive close boundary.
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=connector) as http_session:
        if flush_cache_before:
            await _flush_server_cache(
                http_session,
                base_url,
                role="server",
                admin_api_key=admin_api_key,
            )

        # Phase 1: WARMUP priming turns (not timed in profiling metrics).
        warmup_count = 0
        if run_warmup_phase:
            warmup_turns = [
                (sess.session_id, sess.warmup_turn)
                for sess in sessions
                if sess.warmup_turn is not None
            ]
            if warmup_turns:
                w_sem = asyncio.Semaphore(concurrency)

                async def _run_warmup(item):
                    _, w_turn = item
                    async with w_sem:
                        await _send_generate_stream(
                            http_session, base_url, w_turn, timeout_s=timeout_s
                        )

                await asyncio.gather(*(_run_warmup(item) for item in warmup_turns))
                warmup_count = len(warmup_turns)

        # Phase 2: PROFILING closed-loop multi-turn lanes.
        sem = asyncio.Semaphore(concurrency)
        all_rows: list[dict[str, Any]] = []
        t_start = time.monotonic()

        async def _run_session(sess: AgentXSession) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            async with sem:
                for turn in sess.turns:
                    if turn.think_time_s > 0.0:
                        await asyncio.sleep(turn.think_time_s)
                    row = await _send_generate_stream(
                        http_session, base_url, turn, timeout_s=timeout_s
                    )
                    row["session_id"] = sess.session_id
                    rows.append(row)
            return rows

        per_session = await asyncio.gather(*(_run_session(s) for s in sessions))
        duration_s = time.monotonic() - t_start
        for s_rows in per_session:
            all_rows.extend(s_rows)

    ttfts = sorted(r["ttft_ms"] for r in all_rows)
    tpots = sorted(r["tpot_ms"] for r in all_rows if r["completion_tokens"] > 1)
    itls = sorted(r["mean_itl_ms"] for r in all_rows if r["mean_itl_ms"] > 0)
    e2es = sorted(r["e2e_ms"] for r in all_rows)
    total_prompt = sum(r["prompt_tokens"] for r in all_rows)
    total_cached = sum(r["cached_tokens"] for r in all_rows)
    total_output = sum(r["completion_tokens"] for r in all_rows)

    return {
        "concurrency": concurrency,
        "num_sessions": len(sessions),
        "warmup_turns": warmup_count,
        "num_turns": len(all_rows),
        "duration_s": duration_s,
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "total_output_tokens": total_output,
        "cache_hit_rate": (total_cached / total_prompt) if total_prompt else 0.0,
        "input_throughput_tps": total_prompt / duration_s if duration_s > 0 else 0.0,
        "output_throughput_tps": total_output / duration_s if duration_s > 0 else 0.0,
        "mean_ttft_ms": statistics.mean(ttfts) if ttfts else 0.0,
        "p50_ttft_ms": _percentile(ttfts, 50.0),
        "p90_ttft_ms": _percentile(ttfts, 90.0),
        "mean_tpot_ms": statistics.mean(tpots) if tpots else 0.0,
        "p50_tpot_ms": _percentile(tpots, 50.0),
        "mean_itl_ms": statistics.mean(itls) if itls else 0.0,
        "p50_itl_ms": _percentile(itls, 50.0),
        "mean_e2e_ms": statistics.mean(e2es) if e2es else 0.0,
        "turns": all_rows,
    }


async def _send_1p1d_turn(
    http_session: Any,
    prefill_url: str,
    decode_url: str,
    bootstrap_host: str,
    bootstrap_port: int,
    turn: AgentXTurn,
    *,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Send one 1P1D turn concurrently to prefill and decode with matched bootstrap_room."""
    room = random.SystemRandom().getrandbits(63)
    base_payload = {
        "input_ids": turn.input_ids,
        "bootstrap_host": bootstrap_host,
        "bootstrap_port": int(bootstrap_port),
        "bootstrap_room": room,
        "sampling_params": {
            "max_new_tokens": turn.output_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
        },
    }
    p_payload = dict(base_payload, stream=False)
    d_payload = dict(base_payload, stream=True)

    t0 = time.monotonic()

    async def _call_prefill() -> dict[str, Any]:
        async with http_session.post(
            f"{prefill_url.rstrip('/')}/generate",
            json=p_payload,
            timeout=timeout_s,
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(
                    f"1P1D prefill /generate failed ({resp.status}): {body[:300]}"
                )
            data = await resp.json()
            _check_generate_event_for_error(data, role="1P1D prefill")
            return data

    async def _call_decode() -> dict[str, Any]:
        first_tok_t: Optional[float] = None
        last_tok_t: Optional[float] = None
        prev_out_tokens = 0
        itls_ms: list[float] = []
        last_meta: dict[str, Any] = {}
        saw_done = False
        buf = b""
        async with http_session.post(
            f"{decode_url.rstrip('/')}/generate",
            json=d_payload,
            timeout=timeout_s,
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(
                    f"1P1D decode /generate failed ({resp.status}): {body[:300]}"
                )
            async for chunk in resp.content.iter_any():
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.rstrip(b"\r")
                    if not line.startswith(b"data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    if raw == b"[DONE]":
                        saw_done = True
                        continue
                    now = time.monotonic()
                    evt = json.loads(raw)
                    _check_generate_event_for_error(evt, role="1P1D decode")
                    meta = evt.get("meta_info") or {}
                    if meta:
                        last_meta = meta
                    cur_out = int(meta.get("completion_tokens", 0))
                    if cur_out > prev_out_tokens:
                        if first_tok_t is None:
                            first_tok_t = now
                        elif last_tok_t is not None:
                            delta_tok = cur_out - prev_out_tokens
                            itls_ms.append((now - last_tok_t) * 1000.0 / delta_tok)
                        last_tok_t = now
                        prev_out_tokens = cur_out
        t_end = time.monotonic()
        comp_tokens = int(last_meta.get("completion_tokens", prev_out_tokens))
        _validate_stream_completion(
            role="1P1D decode",
            saw_done=saw_done,
            comp_tokens=comp_tokens,
            expected_output_tokens=turn.output_tokens,
            first_tok_t=first_tok_t,
            last_meta=last_meta,
        )
        return {
            "first_tok_t": first_tok_t if first_tok_t is not None else t_end,
            "t_end": t_end,
            "prev_out_tokens": prev_out_tokens,
            "itls_ms": itls_ms,
            "meta": last_meta,
        }

    p_res, d_res = await asyncio.gather(_call_prefill(), _call_decode())
    p_meta = p_res.get("meta_info") or {}
    d_meta = d_res["meta"]
    ttft_ms = (d_res["first_tok_t"] - t0) * 1000.0
    e2e_ms = (d_res["t_end"] - t0) * 1000.0
    comp_tokens = int(d_meta.get("completion_tokens", d_res["prev_out_tokens"]))
    prompt_tokens = int(
        d_meta.get("prompt_tokens") or p_meta.get("prompt_tokens") or turn.prompt_tokens
    )
    # In 1P1D, prefix reuse happens on the prefill instance's RadixCache.
    cached_tokens = int(p_meta.get("cached_tokens", d_meta.get("cached_tokens", 0)))
    tpot_ms = (
        (e2e_ms - ttft_ms) / max(1, comp_tokens - 1) if comp_tokens > 1 else 0.0
    )
    itls = d_res["itls_ms"]
    return {
        "turn_idx": turn.turn_idx,
        "stream_id": turn.stream_id,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": comp_tokens,
        "expected_output_tokens": turn.output_tokens,
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "tpot_ms": tpot_ms,
        "mean_itl_ms": statistics.mean(itls) if itls else 0.0,
        "think_time_s": turn.think_time_s,
    }


async def replay_agentx_1p1d_sessions(
    prefill_url: str,
    decode_url: str,
    bootstrap_host: str,
    bootstrap_port: int,
    sessions: Sequence[AgentXSession],
    *,
    concurrency: int = 8,
    flush_cache_before: bool = True,
    admin_api_key: Optional[str] = None,
    run_warmup_phase: bool = True,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Run closed-loop multi-turn AgentX replay against a live 1P1D deployment."""
    import aiohttp

    # Avoid reusing sockets right at uvicorn's default 5s keep-alive close boundary.
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=connector) as http_session:
        if flush_cache_before:
            for role, url in (("prefill", prefill_url), ("decode", decode_url)):
                await _flush_server_cache(
                    http_session,
                    url,
                    role=role,
                    admin_api_key=admin_api_key,
                )

        warmup_count = 0
        if run_warmup_phase:
            warmup_turns = [
                (sess.session_id, sess.warmup_turn)
                for sess in sessions
                if sess.warmup_turn is not None
            ]
            if warmup_turns:
                w_sem = asyncio.Semaphore(concurrency)

                async def _run_warmup(item):
                    _, w_turn = item
                    async with w_sem:
                        await _send_1p1d_turn(
                            http_session,
                            prefill_url,
                            decode_url,
                            bootstrap_host,
                            bootstrap_port,
                            w_turn,
                            timeout_s=timeout_s,
                        )

                await asyncio.gather(*(_run_warmup(item) for item in warmup_turns))
                warmup_count = len(warmup_turns)

        sem = asyncio.Semaphore(concurrency)
        all_rows: list[dict[str, Any]] = []
        t_start = time.monotonic()

        async def _run_session(sess: AgentXSession) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            async with sem:
                for turn in sess.turns:
                    if turn.think_time_s > 0.0:
                        await asyncio.sleep(turn.think_time_s)
                    row = await _send_1p1d_turn(
                        http_session,
                        prefill_url,
                        decode_url,
                        bootstrap_host,
                        bootstrap_port,
                        turn,
                        timeout_s=timeout_s,
                    )
                    row["session_id"] = sess.session_id
                    rows.append(row)
            return rows

        per_session = await asyncio.gather(*(_run_session(s) for s in sessions))
        duration_s = time.monotonic() - t_start
        for s_rows in per_session:
            all_rows.extend(s_rows)

    ttfts = sorted(r["ttft_ms"] for r in all_rows)
    tpots = sorted(r["tpot_ms"] for r in all_rows if r["completion_tokens"] > 1)
    itls = sorted(r["mean_itl_ms"] for r in all_rows if r["mean_itl_ms"] > 0)
    e2es = sorted(r["e2e_ms"] for r in all_rows)
    total_prompt = sum(r["prompt_tokens"] for r in all_rows)
    total_cached = sum(r["cached_tokens"] for r in all_rows)
    total_output = sum(r["completion_tokens"] for r in all_rows)

    return {
        "mode": "1p1d",
        "concurrency": concurrency,
        "num_sessions": len(sessions),
        "warmup_turns": warmup_count,
        "num_turns": len(all_rows),
        "duration_s": duration_s,
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "total_output_tokens": total_output,
        "cache_hit_rate": (total_cached / total_prompt) if total_prompt else 0.0,
        "input_throughput_tps": total_prompt / duration_s if duration_s > 0 else 0.0,
        "output_throughput_tps": total_output / duration_s if duration_s > 0 else 0.0,
        "mean_ttft_ms": statistics.mean(ttfts) if ttfts else 0.0,
        "p50_ttft_ms": _percentile(ttfts, 50.0),
        "p90_ttft_ms": _percentile(ttfts, 90.0),
        "mean_tpot_ms": statistics.mean(tpots) if tpots else 0.0,
        "p50_tpot_ms": _percentile(tpots, 50.0),
        "mean_itl_ms": statistics.mean(itls) if itls else 0.0,
        "p50_itl_ms": _percentile(itls, 50.0),
        "mean_e2e_ms": statistics.mean(e2es) if e2es else 0.0,
        "turns": all_rows,
    }

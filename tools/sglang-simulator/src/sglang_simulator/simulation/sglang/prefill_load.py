"""Compatibility helper for prefill waiting-uncached-token load reporting."""

from dataclasses import fields


def waiting_for_prefill_excluding_bootstrap(probe) -> int:
    """Count pending uncached tokens from regular waiters and unfinished chunk only."""
    matched = probe.waiting_queue_prefix_matched()
    miss = 1.0 - probe.get_recent_cache_hit_rate()
    pending = 0
    for request in probe.get_waiting_queue():
        if not matched:
            pending += int(request.seqlen * miss)
            continue
        cached = request.num_matched_prefix_tokens
        uncached = max(0, request.seqlen - cached)
        if probe.get_waiting_storage_span is not None:
            span = probe.get_waiting_storage_span(request.cache_request_handle)
            if span is not None:
                uncached -= max(0, min(span[1], request.seqlen) - max(span[0], cached))
        pending += uncached
    chunk = probe.get_chunked_req()
    if chunk is not None:
        pending += max(0, chunk.seqlen - chunk.prefix_len)
    return pending


def align_prefill_load_exclude_bootstrap(scheduler) -> None:
    """Replace ``scheduler.load_inquirer`` with the bootstrap-excluding variant."""
    from sglang.srt.managers.scheduler_components.load_inquirer import (
        SchedulerLoadInquirer,
    )

    class BootstrapExcludingPrefillInquirer(SchedulerLoadInquirer):
        __slots__ = ()
        get_num_waiting_uncached_tokens = waiting_for_prefill_excluding_bootstrap

    original = scheduler.load_inquirer
    if type(original) is not SchedulerLoadInquirer:
        raise ValueError(
            f"Unexpected load_inquirer type for bootstrap-excluding alignment: "
            f"{type(original).__name__}"
        )
    scheduler.load_inquirer = BootstrapExcludingPrefillInquirer(
        **{field.name: getattr(original, field.name) for field in fields(original)}
    )

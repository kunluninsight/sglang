import heapq
import importlib
import json
import os
import time
from dataclasses import asdict
from functools import partial
from typing import Any

from sglang_simulator.compat import validate_simulator_server_args
from sglang_simulator.hook import (
    BaseHook,
    is_class_hook_matched,
    validate_required_class_hooks,
)
from sglang_simulator.hook.utils import get_obj_from_args
from sglang_simulator.simulation.manager import ConfigManager, Envs, StateManager
from sglang_simulator.simulation.sglang.disaggregation import (
    notify_blocking_prefill_complete,
    record_blocking_prefill_wave,
)
from sglang_simulator.simulation.sglang.forward_timing import (
    SIM_PP_TIMING_KEY,
    ForwardTiming,
)
from sglang_simulator.simulation.sglang.kv_waves import (
    compute_request_state_bytes,
    extract_kv_layout,
)
from sglang_simulator.simulation.sglang.parallel import is_pp_rank_zero
from sglang_simulator.simulation.sglang.req_stats_manager import request_stats_manager
from sglang_simulator.simulation.types import (
    RequestStats,
    SimulationMode,
)
from sglang_simulator.simulation.utils import (
    calc_iteration_metrics,
    calc_metrics,
)
from sglang_simulator.utils import get_logger
from sglang_simulator.utils.json import CustomJsonEncoder

# Idle step used when no KV transfer completion is pending.
IDLE_CLOCK_STEP_S = 0.005

logger = get_logger("sgl_simulator")


def simulation_mode_log_message(mode: SimulationMode) -> str:
    return f"SGLang Simulator simulation mode: {mode.value}"


def _aggregate_stage_predictor_metrics(
    stage_metrics: tuple[dict, ...],
) -> dict:
    """Aggregate per-stage predictor metrics (e.g. ReplayTimePredictor) across PP ranks."""
    non_empty = [m for m in stage_metrics if m]
    if not non_empty:
        return {}
    if any("replay_exact_match_steps" in m for m in non_empty):
        hits = sum(int(m.get("replay_exact_match_steps", 0)) for m in non_empty)
        misses = sum(int(m.get("replay_miss_steps", 0)) for m in non_empty)
        zero_fb = sum(int(m.get("replay_zero_fallback_steps", 0)) for m in non_empty)
        knn_fb = sum(int(m.get("replay_knn_fallback_steps", 0)) for m in non_empty)
        total = hits + misses
        return {
            "replay_exact_match_steps": hits,
            "replay_miss_steps": misses,
            "replay_zero_fallback_steps": zero_fb,
            "replay_knn_fallback_steps": knn_fb,
            "replay_fallback_rate": misses / total if total else 0.0,
            "replay_stage_metrics": [dict(m) for m in stage_metrics],
        }
    merged: dict = {}
    for m in non_empty:
        merged.update(m)
    return merged


def _extract_simulation_timing(result):
    timing = getattr(result, "simulation_timing", None)
    if timing is not None:
        return timing
    timing = getattr(getattr(result, "logits_output", None), "simulation_timing", None)
    if timing is not None:
        return timing
    return getattr(
        getattr(result, "pp_hidden_states_proxy_tensors", None),
        "simulation_timing",
        None,
    )


class C_SglangPrefillAdderHook(BaseHook):
    HOOK_CLASS_NAME = "PrefillAdder"
    HOOK_MODULE_NAME = "sglang.srt.managers.schedule_policy"

    @classmethod
    def hook(cls, target):
        original_add_one_req = target.add_one_req

        def wrapped_add_one_req(self, req, *args, **kwargs):
            if is_pp_rank_zero():
                req_infos = request_stats_manager.get_req_stats(req.rid)
                if req_infos.queue_end == -1:
                    req_infos.before_adder_device_hit_len = req.prefix_len
                    req_infos.final_host_hit_len = req.host_hit_length

            return original_add_one_req(self, req, *args, **kwargs)

        target.add_one_req = wrapped_add_one_req


class ReqDispatcher:
    _instance = None
    _initialized = False

    def __new__(cls, mode):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, mode: SimulationMode):
        if self.__class__._initialized:
            return

        self.mode = mode
        # If the simulation mode is `BLOCKING`, all requests are released immediately.
        # If the simulation mode is `OFFLINE`, only control requests, such as `flush_cache`
        # and `server_info`, are released immediately.
        self.immediate_release_requests = []
        self.future_queue: list[tuple[float, int, Any]] = (
            []
        )  # tuple(created time, salt, request)
        self.offline_recv_all_requests = False
        self.profile_active = False

    @staticmethod
    def simulation_created_time_s(simulation_args: dict) -> float:
        if "created_time_ms" in simulation_args:
            return simulation_args["created_time_ms"] / 1000.0
        return simulation_args["created_time"]

    def has_next(self) -> bool:
        return len(self.future_queue) > 0

    def next_req_from_future_ts(self) -> float:
        return self.future_queue[0][0]

    def reset(self) -> None:
        self.immediate_release_requests.clear()
        self.future_queue.clear()
        self.offline_recv_all_requests = False

    def add(self, reqs: list):
        if self.mode == SimulationMode.BLOCKING:
            self.immediate_release_requests.extend(reqs)
        elif self.mode == SimulationMode.OFFLINE:
            if self.offline_recv_all_requests:
                self.immediate_release_requests.extend(reqs)
                return

            gen_requests = []
            time.sleep(0.05)  # waiting requests

            for req in reqs:
                if req.__class__.__name__ == "TokenizedGenerateReqInput":
                    gen_requests.append(req)
                else:
                    # Such as: /profile_start, /flush_cache, etc.
                    self.immediate_release_requests.append(req)

            # Add requests to future queue
            for req in gen_requests:
                sim_params = None
                if req.sampling_params.custom_params is not None:
                    sim_params = req.sampling_params.custom_params.get("simulation")
                if sim_params is None:
                    # There are some warm-up requests when starting the server without --skip-server-warmup.
                    self.immediate_release_requests.append(req)
                    logger.warning(
                        "Failed to extract the simulation parameters required for simulation from the request. Ignore this warning if the request is a warm-up request."
                    )
                    continue
                if sim_params.get("queue_start"):
                    logger.debug(
                        "Add request to waiting queue with custom queue start timestamp."
                    )

                self.future_queue.append(
                    (
                        sim_params.get("queue_start")
                        or self.simulation_created_time_s(sim_params),
                        time.time_ns(),  # The request is not comparable, so add the salt to avoid comparison.
                        req,
                    )
                )

            if len(self.future_queue) != 0:
                _, _, gen_req = self.future_queue[-1]
                total_request = gen_req.sampling_params.custom_params["simulation"][
                    "total_request"
                ]

                if len(self.future_queue) == total_request:
                    self.offline_recv_all_requests = True
                    heapq.heapify(self.future_queue)
                    logger.info("All requests received. Starting simulation now.")
                else:
                    logger.info(
                        f"Offline simulation mode enabled. {total_request} requests expected in total. Received {len(self.future_queue)} requests so far."
                    )

    def dispatch(self) -> list:
        recv_reqs = []

        recv_reqs.extend(self.immediate_release_requests)
        self.immediate_release_requests.clear()

        if self.mode == SimulationMode.OFFLINE and self.offline_recv_all_requests:
            # Process the arrived requests only after all requests have been added to the future queue
            current_timestamp = StateManager.get_global_clock()
            while len(self.future_queue) > 0:
                enqueue_time, _, req = self.future_queue[0]
                if enqueue_time > current_timestamp:
                    break
                recv_reqs.append(req)
                heapq.heappop(self.future_queue)

        now = time.time()
        for req in recv_reqs:
            if req.__class__.__name__ in [
                "BatchTokenizedGenerateReqInput",
                "TokenizedGenerateReqInput",
            ]:
                simulation_args = None
                if req.sampling_params.custom_params is not None:
                    simulation_args = req.sampling_params.custom_params.get(
                        "simulation"
                    )
                # The warm-up request might not include any simulation arguments.
                if simulation_args is None:
                    if self.mode != SimulationMode.BLOCKING or not self.profile_active:
                        continue
                    simulation_args = {}
                req_stats = request_stats_manager.get_req_stats(req.rid)
                req_stats.rid = req.rid
                req_stats.input_length = len(req.input_ids)
                req_stats.output_length = req.sampling_params.max_new_tokens

                if self.mode == SimulationMode.BLOCKING:
                    req_stats.created_time = simulation_args.get(
                        "server_created_time", now
                    )
                    req_stats.last_event_time = req_stats.created_time
                    req_stats.queue_start = now
                elif self.mode == SimulationMode.OFFLINE:
                    req_stats.created_time = self.simulation_created_time_s(
                        simulation_args
                    )
                    req_stats.last_event_time = req_stats.created_time
                    # Align with the real queue start timestamp if queue_start is not None. For debugging only.
                    queue_start = simulation_args.get("queue_start")
                    if queue_start is not None:
                        StateManager.set_global_clock(queue_start)
                    req_stats.queue_start = StateManager.get_global_clock()

        if recv_reqs and StateManager.get_last_real_time_ts() == 0:
            StateManager.set_last_real_time_ts(time.time())
            # An OFFLINE clock is 0 after a reset and may already sit at the first
            # arrival; rewinding it would serve that request before it arrived.
            if self.mode == SimulationMode.BLOCKING:
                StateManager.set_global_clock(now)

        return recv_reqs


class C_SchedulerRequestReceiver(BaseHook):
    HOOK_CLASS_NAME = "SchedulerRequestReceiver"
    HOOK_MODULE_NAME = "sglang.srt.managers.scheduler_components.request_receiver"

    # Older SGLang versions receive requests directly on Scheduler; that path is
    # patched by C_SchedulerHook instead.
    REQUIRED = False

    REQ_DISPATCHER: ReqDispatcher = ReqDispatcher(
        SimulationMode(Envs.simulation_mode())
    )

    @classmethod
    def hook(cls, target):
        original_recv_requests = target.recv_requests

        def wrapped_recv_requests(self, *args, **kwargs):
            recv_reqs = original_recv_requests(self, *args, **kwargs)
            # Non-zero PP stages receive already-admitted requests relayed from
            # the previous stage; pass them through verbatim to keep PP in step.
            if not is_pp_rank_zero():
                return recv_reqs
            C_SchedulerRequestReceiver.REQ_DISPATCHER.add(recv_reqs)
            return C_SchedulerRequestReceiver.REQ_DISPATCHER.dispatch()

        target.recv_requests = wrapped_recv_requests


class C_SchedulerHook(BaseHook):
    HOOK_CLASS_NAME = "Scheduler"
    HOOK_MODULE_NAME = "sglang.srt.managers.scheduler"

    ITERATION_STATS: list[dict] = []
    TOTAL_PREDICTOR_TIME_COST = 0
    GET_NEW_BATCH_PREFILL_TIME_COST = 0

    # Reported in a prefill instance's metrics.json; the PD runner builds KV
    # waves from it.
    KV_LAYOUT: dict | None = None
    PP_STAGE_PREDICTOR_METRICS: tuple[dict, ...] | None = None
    SIM_MODE = SimulationMode(Envs.simulation_mode())
    # Shared singleton instance with `C_SchedulerRequestReceiver.REQ_DISPATCHER`.
    REQ_DISPATCHER = ReqDispatcher(SIM_MODE)

    @classmethod
    def hook(cls, target):
        original_init = target.__init__
        original_recv_requests = getattr(target, "recv_requests", None)
        original_prefetch_kvcache = target._prefetch_kvcache
        original_get_new_batch_prefill = target.get_new_batch_prefill
        original_get_new_prebuilt_batch = target.get_new_prebuilt_batch
        original_run_batch = target.run_batch
        original_process_batch_result = target.process_batch_result
        original_init_request_dispatcher = target.init_request_dispatcher
        original_pp_launch_batch = getattr(target, "_pp_launch_batch", None)
        original_pp_prepare_tensor_dict = getattr(
            target, "_pp_prepare_tensor_dict", None
        )
        original_pp_prep_batch_result = getattr(target, "_pp_prep_batch_result", None)
        original_pp_make_skip_output_result = getattr(
            target, "_pp_make_skip_output_result", None
        )
        original_pp_result_done_event = getattr(target, "_pp_result_done_event", None)

        def wrapped_init(self, *args, **kwargs):
            logger.info(simulation_mode_log_message(C_SchedulerHook.SIM_MODE))
            # Supported entry points prepare the final config before publication.
            server_args = get_obj_from_args(
                "sglang.srt.server_args.ServerArgs", *args, **kwargs
            )
            validate_simulator_server_args(server_args)
            original_init(self, *args, **kwargs)
            validate_required_class_hooks()
            if original_recv_requests is None and not is_class_hook_matched(
                C_SchedulerRequestReceiver
            ):
                raise RuntimeError(
                    "SGLang Simulator could not hook a request receiver. The "
                    "simulator must be adapted to this SGLang revision."
                )

            if self.server_args.disaggregation_mode == "prefill":
                kv_args = self.disagg_prefill_bootstrap_queue.kv_manager.kv_args
                kv_pool = getattr(
                    self.disagg_prefill_bootstrap_queue, "token_to_kv_pool", None
                )
                if kv_pool is None:
                    allocator = getattr(self, "token_to_kv_pool_allocator", None)
                    kv_pool = (
                        allocator.get_kvcache()
                        if allocator is not None
                        and hasattr(allocator, "get_kvcache")
                        else getattr(self, "token_to_kv_pool", None)
                    )
                C_SchedulerHook.KV_LAYOUT = extract_kv_layout(
                    kv_args,
                    self.chunked_prefill_size,
                    kv_pool=kv_pool,
                )
                logger.info(
                    "PD Prefill KV_LAYOUT: bytes_per_token=%.1f, "
                    "state_bytes_per_request=%d (%.2f MiB), page_size=%d",
                    C_SchedulerHook.KV_LAYOUT["bytes_per_token"],
                    C_SchedulerHook.KV_LAYOUT.get("state_bytes_per_request", 0),
                    C_SchedulerHook.KV_LAYOUT.get("state_bytes_per_request", 0)
                    / (1024 * 1024),
                    C_SchedulerHook.KV_LAYOUT["page_size"],
                )

        def wrapped_recv_requests(self, *args, **kwargs) -> list:
            recv_reqs = original_recv_requests(self, *args, **kwargs)
            if not is_pp_rank_zero():
                return recv_reqs
            C_SchedulerHook.REQ_DISPATCHER.add(recv_reqs)
            return C_SchedulerHook.REQ_DISPATCHER.dispatch()

        def waits_without_batch(scheduler, running_batch) -> bool:
            """No batch runs, but a request waits to be scheduled or for its KV."""
            decode_queues = (
                scheduler.disagg_decode_prealloc_queue,
                scheduler.disagg_decode_transfer_queue,
            )
            return len(running_batch.reqs) == 0 and (
                len(scheduler.waiting_queue) > 0
                or any(
                    queue is not None and len(queue.queue) > 0
                    for queue in decode_queues
                )
            )

        def idle_advance() -> float:
            # Land exactly on the next KV transfer completion, since a fixed step
            # would round every transfer up, but never past the next arrival.
            now = StateManager.get_global_clock()
            target = StateManager.next_pending_transfer_completion(now)
            if target is None:
                return IDLE_CLOCK_STEP_S

            if C_SchedulerHook.SIM_MODE == SimulationMode.OFFLINE and (
                C_SchedulerHook.REQ_DISPATCHER.has_next()
            ):
                target = min(
                    target, C_SchedulerHook.REQ_DISPATCHER.next_req_from_future_ts()
                )

            return max(0.0, target - now)

        def account_new_batch(scheduler, new_batch, running_batch) -> None:
            """Record queueing for an admitted batch, or move an idle clock."""
            now = time.time()
            if new_batch is not None:
                for req in new_batch.reqs:
                    req_stats = request_stats_manager.get_req_stats(req.rid)
                    if req_stats.queue_end == -1:
                        req_stats.final_device_hit_len = req.cached_tokens
                        if C_SchedulerHook.SIM_MODE == SimulationMode.BLOCKING:
                            req_stats.queue_end = now
                        else:
                            req_stats.queue_end = StateManager.get_global_clock()
                    else:
                        # Chunked request
                        pass
            elif (
                C_SchedulerHook.SIM_MODE == SimulationMode.OFFLINE
                and waits_without_batch(scheduler, running_batch)
            ):
                # Prefetching, or a decode instance waiting on a KV cache transfer:
                # those requests sit in the transfer queue, not in waiting_queue.
                advance = idle_advance()
                StateManager.step_global_clock(advance)
                StateManager.set_current_inference_dur(advance)
            else:
                # Idle stage, there are some requests pendding in the future queue.
                has_inflight_pp_mb = any(
                    mb is not None for mb in getattr(scheduler, "mbs", ())
                )
                if C_SchedulerHook.SIM_MODE == SimulationMode.OFFLINE and (
                    C_SchedulerHook.REQ_DISPATCHER.has_next()
                    and not getattr(scheduler, "result_queue", ())
                    and not has_inflight_pp_mb
                    and len(running_batch.reqs) == 0
                ):
                    next_created_time = (
                        C_SchedulerHook.REQ_DISPATCHER.next_req_from_future_ts()
                    )
                    # Host work can consume the idle gap; do not charge it again after the jump.
                    last_real_time = StateManager.get_last_real_time_ts()
                    if last_real_time and not ConfigManager.ignore_cpu_overhead():
                        StateManager.step_global_clock(
                            StateManager.elapsed_without_prediction(now)
                        )
                    StateManager.set_global_clock(
                        max(StateManager.get_global_clock(), next_created_time + 1e-6)
                    )
                    StateManager.set_last_real_time_ts(now)

        def wrapped_get_new_batch_prefill(self, *args, **kwargs):
            start = time.perf_counter()
            result = original_get_new_batch_prefill(self, *args, **kwargs)
            C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST = (
                time.perf_counter() - start
            )
            if not is_pp_rank_zero():
                return result

            # Accept both a plan wrapper and a direct batch return value.
            new_batch = getattr(result, "batch_to_run", result)

            # A plan reports the running batch before self.running_batch is updated.
            running_batch = getattr(result, "running_batch", self.running_batch)

            account_new_batch(self, new_batch, running_batch)
            logger.debug(
                f"Get new batch prefill: global iteration={StateManager.get_iteration()}, "
                f"new batch={new_batch.batch_size() if new_batch is not None else 0}, "
                f"waiting queue={len(self.waiting_queue)}"
            )

            return result

        def wrapped_get_new_prebuilt_batch(self, *args, **kwargs):
            start = time.perf_counter()
            new_batch = original_get_new_prebuilt_batch(self, *args, **kwargs)
            C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST = (
                time.perf_counter() - start
            )

            account_new_batch(self, new_batch, self.running_batch)
            if new_batch is not None:
                for req in new_batch.reqs:
                    req_stats = request_stats_manager.get_req_stats(req.rid)
                    # A single-token request finishes next, with no forward to record its service time.
                    if (
                        req_stats.output_length == 1
                        and not req_stats.gen_token_latencies
                    ):
                        req_stats.last_event_time = req_stats.queue_end
                        req_stats.gen_token_latencies.append(
                            req_stats.queue_end - req_stats.created_time
                        )
            logger.debug(
                f"Get new prebuilt batch: global iteration={StateManager.get_iteration()}, "
                f"new batch={new_batch.batch_size() if new_batch is not None else 0}, "
                f"prealloc queue={len(self.disagg_decode_prealloc_queue.queue)}, "
                f"transfer queue={len(self.disagg_decode_transfer_queue.queue)}"
            )
            return new_batch

        def wrapped_prefetch_kvcache(self, req, *args, **kwargs):
            original_prefetch_kvcache(self, req, *args, **kwargs)
            if is_pp_rank_zero():
                req_stats = request_stats_manager.get_req_stats(req.rid)
                req_stats.recv_device_hit_len = req.prefix_len
                req_stats.recv_host_hit_len = req.host_hit_length

        def wrapped_run_batch(self, batch, *args, **kwargs):
            record_early_sends = (
                self.server_args.disaggregation_mode == "prefill"
                and batch is not None
                and batch.forward_mode.is_extend()
            )
            sent_before = (
                [req.start_send_idx for req in batch.reqs] if record_early_sends else []
            )

            result = original_run_batch(self, batch, *args, **kwargs)
            if record_early_sends:
                # The overlap loop can schedule the next chunk on the same Req
                # before consuming this result. Keep the launch-time boundaries.
                result.simulation_prefill_ends = [req.extend_end for req in batch.reqs]
                # SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX sends a cached
                # prefix before the forward; the clock still reads the batch start.
                batch_start = StateManager.get_global_clock()
                now_wall = time.time()
                bpt = (
                    float(C_SchedulerHook.KV_LAYOUT["bytes_per_token"])
                    if C_SchedulerHook.KV_LAYOUT is not None
                    else 0.0
                )
                for req, before in zip(batch.reqs, sent_before):
                    # A prior in-flight chunk can also advance start_send_idx.
                    # Its completion is recorded with that chunk's own result.
                    if before < req.start_send_idx <= req.cached_tokens:
                        req_stats = request_stats_manager.get_req_stats(req.rid)
                        req_stats.kv_prefill_chunks.append(
                            {"t": batch_start, "extend_end": req.start_send_idx}
                        )
                        if C_SchedulerHook.SIM_MODE == SimulationMode.BLOCKING:
                            record_blocking_prefill_wave(
                                str(req.rid),
                                num_tokens=int(req.start_send_idx - before),
                                bytes_per_token=bpt,
                                wave_ready_wall_s=now_wall,
                                wave_index=0,
                                req_created_wall_s=getattr(
                                    req, "_sim_created_wall_s", None
                                ),
                            )

            if _extract_simulation_timing(result) is not None:
                # The overlap loop may schedule a second batch before consuming
                # this one. Associate pre-forward work with its own result.
                result.simulation_preprocess = (
                    C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST
                )
                result.simulation_l2_stats = StateManager.pop_hicache_l2_load_stats()
            return result

        def wrapped_pp_launch_batch(
            self, mb_id, cur_batch, pp_proxy_tensors, mb_metadata, last_rank_comm_queue
        ):
            result, event = original_pp_launch_batch(
                self,
                mb_id,
                cur_batch,
                pp_proxy_tensors,
                mb_metadata,
                last_rank_comm_queue,
            )
            stage_timing = _extract_simulation_timing(result)
            md = mb_metadata[mb_id]
            if md is not None and stage_timing is not None:
                md._sim_pp_stage_timing = stage_timing
                md._sim_pp_preprocess = getattr(
                    result,
                    "simulation_preprocess",
                    C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST,
                )
                md._sim_pp_l2_stats = getattr(
                    result,
                    "simulation_l2_stats",
                    StateManager.pop_hicache_l2_load_stats(),
                )
                md._sim_pp_prefill_ends = getattr(
                    result, "simulation_prefill_ends", None
                )
            return result, event

        def wrapped_pp_prepare_tensor_dict(self, result, batch):
            tensor_dict = original_pp_prepare_tensor_dict(self, result, batch)
            timing = _extract_simulation_timing(result)
            if timing is not None:
                node_rank = int(getattr(self.server_args, "node_rank", 0))
                tensor_dict[SIM_PP_TIMING_KEY] = timing.to_pp_payload(
                    node_rank=node_rank
                )
            return tensor_dict

        def wrapped_pp_prep_batch_result(self, batch, mb_metadata, pp_outputs):
            output_result = original_pp_prep_batch_result(
                self, batch, mb_metadata, pp_outputs
            )
            # Read without popping: non-last ranks forward pp_outputs.tensors
            # around the PP ring on the next iteration.
            payload = (
                pp_outputs.tensors.get(SIM_PP_TIMING_KEY)
                if pp_outputs is not None
                else None
            )
            if payload is not None:
                local_node_rank = int(getattr(self.server_args, "node_rank", 0))
                timing = ForwardTiming.from_pp_payload(
                    payload,
                    mode=C_SchedulerHook.SIM_MODE,
                    local_node_rank=local_node_rank,
                )
                if not is_pp_rank_zero():
                    # PP0 already synchronized this output before relaying it
                    # around the ring; avoid re-sleeping on stale payloads.
                    timing.synchronized = True
                output_result.simulation_timing = timing
                if mb_metadata is not None:
                    mb_metadata._sim_pp_output_timing = timing
                    output_result.simulation_preprocess = getattr(
                        mb_metadata, "_sim_pp_preprocess", 0.0
                    )
                    output_result.simulation_l2_stats = getattr(
                        mb_metadata,
                        "_sim_pp_l2_stats",
                        StateManager.pop_hicache_l2_load_stats(),
                    )
                    prefill_ends = getattr(mb_metadata, "_sim_pp_prefill_ends", None)
                    if prefill_ends is not None:
                        output_result.simulation_prefill_ends = prefill_ends
            return output_result

        def wrapped_pp_make_skip_output_result(self, batch, mb_metadata):
            next_pp_outputs, batch_result, d2h_event = (
                original_pp_make_skip_output_result(self, batch, mb_metadata)
            )
            stage_timing = (
                getattr(mb_metadata, "_sim_pp_stage_timing", None)
                if mb_metadata is not None
                else None
            )
            if stage_timing is not None:
                batch_result.simulation_timing = stage_timing
                batch_result.simulation_preprocess = getattr(
                    mb_metadata, "_sim_pp_preprocess", 0.0
                )
                batch_result.simulation_l2_stats = getattr(
                    mb_metadata,
                    "_sim_pp_l2_stats",
                    StateManager.pop_hicache_l2_load_stats(),
                )
            return next_pp_outputs, batch_result, d2h_event

        def wrapped_pp_result_done_event(
            self, mb_metadata, *, side_stream: bool = False
        ):
            native_event = original_pp_result_done_event(
                self, mb_metadata, side_stream=side_stream
            )
            if mb_metadata is None:
                return native_event
            timing = getattr(mb_metadata, "_sim_pp_output_timing", None)
            if timing is not None:
                mb_metadata._sim_pp_output_timing = None
            elif side_stream:
                timing = getattr(mb_metadata, "_sim_pp_stage_timing", None)
            if timing is not None:
                timing.native_event = native_event
                return timing
            return native_event

        def wrapped_process_batch_result(self, batch, result, *args, **kwargs):
            # Decode starts with a token from prefill. A redundant in-flight
            # batch may also retire after the final token has been committed.
            decode_lengths = (
                [len(req.output_ids) for req in batch.reqs]
                if batch is not None
                and self.server_args.disaggregation_mode == "decode"
                else None
            )
            timing = _extract_simulation_timing(result)
            blocked_before = timing.blocked_wall if timing is not None else 0.0
            if timing is not None:
                if is_pp_rank_zero():
                    StateManager.inc_iteration()
                    StateManager.set_current_inference_dur(timing.duration)
                    C_SchedulerHook.TOTAL_PREDICTOR_TIME_COST += timing.prediction_cost
                # Install the batch deadline only for host readback. Native
                # launch, D2H recording, and result queue ordering stay intact.
                timing.native_event = result.copy_done
                result.copy_done = timing
            process_batch_result_start = time.perf_counter()
            try:
                ret = original_process_batch_result(
                    self, batch, result, *args, **kwargs
                )
            finally:
                if timing is not None:
                    result.copy_done = timing.native_event
            process_batch_result_end = time.perf_counter()

            if not is_pp_rank_zero():
                return ret

            if batch is not None:
                if len(batch.reqs) == 0:
                    return ret

                if timing is None:
                    hicache_l2_load_dur = StateManager.pop_hicache_l2_load_dur()
                    hicache_l2_load_stats = StateManager.pop_hicache_l2_load_stats()
                    preprocess = C_SchedulerHook.GET_NEW_BATCH_PREFILL_TIME_COST
                else:
                    hicache_l2_load_dur = timing.load_duration
                    hicache_l2_load_stats = getattr(
                        result,
                        "simulation_l2_stats",
                        StateManager.pop_hicache_l2_load_stats(),
                    )
                    preprocess = getattr(result, "simulation_preprocess", 0.0)
                hicache_l2_backup_dur = StateManager.pop_hicache_l2_backup_dur()
                current_inference_dur = StateManager.get_current_inference_dur()
                now = time.time()
                elapsed = max(now - StateManager.get_last_real_time_ts(), 0.0)
                blocked_wall = timing.blocked_wall if timing else 0.0
                blocked_during_postprocess = max(blocked_wall - blocked_before, 0.0)
                cpu_overhead = 0.0
                if not ConfigManager.ignore_cpu_overhead():
                    host_elapsed = StateManager.elapsed_without_prediction(now)
                    cpu_overhead = max(host_elapsed - blocked_wall, 0.0)
                    # BLOCKING arrivals and completions share the wall clock.
                    StateManager.step_global_clock(
                        elapsed
                        if C_SchedulerHook.SIM_MODE == SimulationMode.BLOCKING
                        else host_elapsed
                    )
                if timing is None:
                    StateManager.step_global_clock(current_inference_dur)
                StateManager.set_last_real_time_ts(now)
                request_response_time = StateManager.get_global_clock()
                # Record Prefill EXTEND completions. The runner converts these
                # events into page-aligned KV waves after the Prefill pass.
                prefill_ends = getattr(result, "simulation_prefill_ends", None)
                is_live_blocking_prefill = (
                    C_SchedulerHook.SIM_MODE == SimulationMode.BLOCKING
                    and self.server_args.disaggregation_mode == "prefill"
                )
                bpt = (
                    float(C_SchedulerHook.KV_LAYOUT["bytes_per_token"])
                    if C_SchedulerHook.KV_LAYOUT is not None
                    else 0.0
                )
                # Request statistics
                for index, req in enumerate(batch.reqs):
                    req_stats = request_stats_manager.get_req_stats(req.rid)
                    previous_length = decode_lengths[index] if decode_lengths else 0
                    finished_prefill = len(req.output_ids) > previous_length
                    req_created_s = getattr(req, "_sim_created_wall_s", None)
                    state_bytes = (
                        compute_request_state_bytes(
                            C_SchedulerHook.KV_LAYOUT,
                            len(getattr(req, "origin_input_ids", ()) or ()),
                        )
                        if (
                            is_live_blocking_prefill
                            and finished_prefill
                            and C_SchedulerHook.KV_LAYOUT is not None
                        )
                        else 0
                    )
                    if prefill_ends is not None:
                        chunk_end = prefill_ends[index]
                        prev_end = (
                            req_stats.kv_prefill_chunks[-1]["extend_end"]
                            if req_stats.kv_prefill_chunks
                            else 0
                        )
                        req_stats.kv_prefill_chunks.append(
                            {
                                "t": request_response_time,
                                "extend_end": chunk_end,
                            }
                        )
                        if is_live_blocking_prefill and chunk_end > prev_end:
                            record_blocking_prefill_wave(
                                str(req.rid),
                                num_tokens=int(chunk_end - prev_end),
                                bytes_per_token=bpt,
                                wave_ready_wall_s=now,
                                wave_index=len(req_stats.kv_prefill_chunks) - 1,
                                extra_bytes=state_bytes,
                                req_created_wall_s=req_created_s,
                            )
                    if finished_prefill:
                        req_stats.gen_token_latencies.append(
                            request_response_time
                            - req_stats.last_event_time  # queue duration
                        )
                        req_stats.last_event_time = request_response_time
                        if is_live_blocking_prefill:
                            notify_blocking_prefill_complete(
                                req,
                                bytes_per_token=bpt,
                                bootstrap_port=self.server_args.disaggregation_bootstrap_port,
                                bootstrap_host=getattr(self.server_args, "host", None),
                                now_wall_s=now,
                                state_bytes_per_request=state_bytes,
                                req_created_wall_s=req_created_s,
                            )
                if timing is not None and timing.stage_predictor_metrics:
                    C_SchedulerHook.PP_STAGE_PREDICTOR_METRICS = (
                        timing.stage_predictor_metrics
                    )
                # Iteration statistics
                iter_record = {
                    "requests": timing.batch.request_info() if timing else [],
                    "forward_latency": current_inference_dur,
                    "l2_load_latency": hicache_l2_load_dur,
                    "l2_blocking_wall_latency": (
                        timing.blocked_load_wall if timing else 0.0
                    ),
                    **hicache_l2_load_stats,
                    "l2_backup_latency": hicache_l2_backup_dur,
                    "preprocess_latency": preprocess,
                    "postprocess_latency": max(
                        process_batch_result_end
                        - process_batch_result_start
                        - blocked_during_postprocess,
                        0.0,
                    ),
                    "cpu_overhead": cpu_overhead,
                }
                if timing is not None and len(timing.stage_durations) > 1:
                    iter_record["stage_latencies"] = list(timing.stage_durations)
                    iter_record["pp_comm_latency"] = timing.comm_duration
                C_SchedulerHook.ITERATION_STATS.append(iter_record)
            else:
                now = time.time()
                if not ConfigManager.ignore_cpu_overhead():
                    elapsed = (
                        max(now - StateManager.get_last_real_time_ts(), 0.0)
                        if C_SchedulerHook.SIM_MODE == SimulationMode.BLOCKING
                        else StateManager.elapsed_without_prediction(now)
                    )
                    StateManager.step_global_clock(elapsed)
                StateManager.set_last_real_time_ts(now)

            return ret

        def override_profile(self, req, *args, **kwargs):
            clock = self.tp_worker.model_runner.simulation_clock
            is_start_profile = req.req_type.name == "START_PROFILE"
            stats: list[RequestStats] = []
            output_dir = Envs.output_dir()

            if is_pp_rank_zero():
                for item in request_stats_manager.get_all_req_stats():
                    if item.rid is not None and item.input_length > 0:
                        stats.append(item)

                stats = sorted(stats, key=lambda req: req.created_time)

                os.makedirs(output_dir, exist_ok=True)

                if len(stats) > 0:
                    min_created_time = stats[0].created_time
                    # Align timestamps
                    for item in stats:
                        item.created_time -= min_created_time
                        item.queue_start -= min_created_time
                        item.queue_end -= min_created_time
                        item.last_event_time -= min_created_time
                        for chunk in item.kv_prefill_chunks:
                            chunk["t"] -= min_created_time

                    metrics = calc_metrics(stats)
                    metrics["time_cost"] = (
                        time.time() - StateManager.get_last_flush_time_ts()
                    )
                    metrics["predictor_time_cost"] = (
                        C_SchedulerHook.TOTAL_PREDICTOR_TIME_COST
                    )
                    metrics.update(
                        calc_iteration_metrics(C_SchedulerHook.ITERATION_STATS, metrics)
                    )
                    if C_SchedulerHook.PP_STAGE_PREDICTOR_METRICS is not None:
                        metrics.update(
                            _aggregate_stage_predictor_metrics(
                                C_SchedulerHook.PP_STAGE_PREDICTOR_METRICS
                            )
                        )
                    else:
                        metrics.update(clock.predictor.get_metrics())
                    if C_SchedulerHook.KV_LAYOUT is not None:
                        metrics["kv_layout"] = C_SchedulerHook.KV_LAYOUT

                    try:
                        with open(f"{output_dir}/metrics.json", "w") as f:
                            f.write(json.dumps(metrics, cls=CustomJsonEncoder) + "\n")

                        with open(f"{output_dir}/iteration.jsonl", "w") as f:
                            for item in C_SchedulerHook.ITERATION_STATS:
                                f.write(json.dumps(item) + "\n")

                        with open(f"{output_dir}/request.jsonl", "w") as f:
                            for item in stats:
                                f.write(json.dumps(asdict(item)) + "\n")

                        logger.info(f"Simulation results saved to {output_dir}.")

                    except Exception as e:
                        logger.error(f"Failed to dump results. Error: {e}")
                else:
                    logger.warning("No request statistics available.")

            clock.ready_at = 0.0
            StateManager.reset()
            StateManager.set_last_flush_time_ts(time.time())
            request_stats_manager.reset()
            C_SchedulerHook.ITERATION_STATS.clear()
            C_SchedulerHook.PP_STAGE_PREDICTOR_METRICS = None
            C_SchedulerHook.TOTAL_PREDICTOR_TIME_COST = 0
            C_SchedulerHook.REQ_DISPATCHER.reset()
            C_SchedulerHook.REQ_DISPATCHER.profile_active = is_start_profile
            clock.predictor.reset_metrics()

            ProfileReqOutput = getattr(
                importlib.import_module("sglang.srt.managers.io_struct"),
                "ProfileReqOutput",
            )
            result = {
                "total_request": len(stats),
                "output_directory": output_dir,
            }

            return ProfileReqOutput(
                success=True,
                message=json.dumps(result),
            )

        def wrapped_init_request_dispatcher(self, *args, **kwargs):
            ret = original_init_request_dispatcher(self, *args, **kwargs)

            _request_dispatcher = getattr(self, "_request_dispatcher", None)

            if _request_dispatcher is not None:
                for ty in _request_dispatcher._mapping.keys():
                    if ty.__name__ == "ProfileReq":
                        _request_dispatcher._mapping[ty] = partial(
                            override_profile, self
                        )
            return ret

        target.__init__ = wrapped_init
        target.get_new_batch_prefill = wrapped_get_new_batch_prefill
        target.get_new_prebuilt_batch = wrapped_get_new_prebuilt_batch
        target.run_batch = wrapped_run_batch
        target.process_batch_result = wrapped_process_batch_result
        target._prefetch_kvcache = wrapped_prefetch_kvcache
        target.init_request_dispatcher = wrapped_init_request_dispatcher

        if original_pp_launch_batch is not None:
            target._pp_launch_batch = wrapped_pp_launch_batch
        if original_pp_prepare_tensor_dict is not None:
            target._pp_prepare_tensor_dict = wrapped_pp_prepare_tensor_dict
        if original_pp_prep_batch_result is not None:
            target._pp_prep_batch_result = wrapped_pp_prep_batch_result
        if original_pp_make_skip_output_result is not None:
            target._pp_make_skip_output_result = wrapped_pp_make_skip_output_result
        if original_pp_result_done_event is not None:
            target._pp_result_done_event = wrapped_pp_result_done_event
        if hasattr(target, "_pp_pd_early_send_enabled"):
            # Simulator replaces Mooncake RDMA with SimulationKVSender + simulated
            # wave timing and has no GPU stream/Event D2H pipeline on CPU.
            target._pp_pd_early_send_enabled = lambda self: False

        if original_recv_requests:
            target.recv_requests = wrapped_recv_requests


class C_ScheduleBatchHook(BaseHook):
    HOOK_CLASS_NAME = "ScheduleBatch"
    HOOK_MODULE_NAME = "sglang.srt.managers.schedule_batch"

    @classmethod
    def hook(cls, target):
        from sglang_simulator.compat import is_cpu_engine_enabled

        if not is_cpu_engine_enabled():
            return
        import torch
        from torch.overrides import TorchFunctionMode

        class CpuBatchTransfers(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.pin_memory:
                    return args[0]
                return func(*args, **(kwargs or {}))

        prepare = target.prepare_for_decode

        def prepare_for_decode(self, *args, **kwargs):
            # Hybrid state tracking pins its host mask before copying it. Both
            # the producer and consumer of that mask are on CPU in this mode.
            with CpuBatchTransfers():
                return prepare(self, *args, **kwargs)

        target.prepare_for_decode = prepare_for_decode

"""Model-runner timing carried by each native forward result."""

import math
import time
from dataclasses import dataclass

from sglang_simulator.simulation.manager import StateManager
from sglang_simulator.simulation.types import SimulationMode
from sglang_simulator.time_predictor import ScheduleBatch, ScheduleRequest

# Metadata key carried inside native PPProxyTensors / PP output tensor dicts.
# Non-tensor entries ride inside parallel_state.send_tensor_dict's metadata list
# with zero activation-tensor allocation.
SIM_PP_TIMING_KEY = "__sglang_sim_pp_timing__"


@dataclass
class ForwardTiming:
    batch: ScheduleBatch
    duration: float
    ready_at: float
    prediction_cost: float
    mode: SimulationMode
    load_duration: float
    visible_load: float
    stage_durations: tuple[float, ...] = ()
    comm_duration: float = 0.0
    stage_predictor_metrics: tuple[dict, ...] = ()
    native_event: object = None
    blocked_wall: float = 0.0
    blocked_load_wall: float = 0.0
    ignore_cpu_overhead: bool = False
    synchronized: bool = False

    def record(self, *args, **kwargs):
        # An async D2H worker may still be recording the native copy event.
        if self.native_event is not None:
            self.native_event.record(*args, **kwargs)

    def synchronize(self):
        if self.native_event is not None:
            self.native_event.synchronize()
        if self.synchronized:
            return
        self.synchronized = True
        if self.mode == SimulationMode.OFFLINE:
            now = _offline_time(self.ignore_cpu_overhead)
            StateManager.step_global_clock(max(self.ready_at - now, 0.0))
        else:
            now = time.monotonic()
            delay = self.ready_at - now
            if delay > 0:
                time.sleep(delay)
                self.blocked_wall += time.monotonic() - now
                self.blocked_load_wall += min(
                    self.visible_load, max(delay - self.duration, 0.0)
                )

    def query(self):
        now = (
            _offline_time(self.ignore_cpu_overhead)
            if self.mode == SimulationMode.OFFLINE
            else time.monotonic()
        )
        return now >= self.ready_at and (
            self.native_event is None or self.native_event.query()
        )

    def to_pp_payload(self, *, node_rank: int = 0) -> dict:
        if self.mode == SimulationMode.BLOCKING:
            delta = self.ready_at - time.monotonic()
            remaining = max(delta, 0.0)
            ready_wall_s = time.time() + delta
        else:
            remaining = 0.0
            ready_wall_s = None
        payload = {
            "reqs": self.batch.request_info(),
            "forward_mode": self.batch.forward_mode,
            "duration": self.duration,
            "ready_at": self.ready_at,
            "remaining": remaining,
            "node_rank": int(node_rank),
            "prediction_cost": self.prediction_cost,
            "load_duration": self.load_duration,
            "visible_load": self.visible_load,
            "stage_durations": list(self.stage_durations),
            "comm_duration": self.comm_duration,
        }
        if ready_wall_s is not None:
            payload["ready_wall_s"] = ready_wall_s
        if self.stage_predictor_metrics:
            payload["stage_predictor_metrics"] = [
                dict(m) for m in self.stage_predictor_metrics
            ]
        return payload

    @classmethod
    def from_pp_payload(
        cls, payload: dict, *, mode: SimulationMode, local_node_rank: int = 0
    ) -> "ForwardTiming":
        reqs = [
            ScheduleRequest(int(ext), int(past))
            for ext, past in payload.get("reqs", ())
        ]
        ready_at = float(payload["ready_at"])
        if mode == SimulationMode.BLOCKING and int(
            payload.get("node_rank", local_node_rank)
        ) != int(local_node_rank):
            # Different nodes have independent CLOCK_MONOTONIC epochs; re-anchor
            # the absolute wall-clock deadline onto this node's monotonic clock
            # so time already spent in transit/queues is NOT waited a second time.
            if payload.get("ready_wall_s") is not None:
                rem = max(float(payload["ready_wall_s"]) - time.time(), 0.0)
            else:
                rem = max(float(payload.get("remaining", 0.0)), 0.0)
            ready_at = time.monotonic() + rem
        return cls(
            batch=ScheduleBatch(reqs, forward_mode=payload.get("forward_mode")),
            duration=float(payload["duration"]),
            ready_at=ready_at,
            prediction_cost=float(payload["prediction_cost"]),
            mode=mode,
            load_duration=float(payload["load_duration"]),
            visible_load=float(payload["visible_load"]),
            stage_durations=tuple(float(d) for d in payload.get("stage_durations", ())),
            comm_duration=float(payload.get("comm_duration", 0.0)),
            stage_predictor_metrics=tuple(
                dict(m) for m in payload.get("stage_predictor_metrics", ())
            ),
        )


def _offline_time(ignore_cpu_overhead):
    if ignore_cpu_overhead:
        return StateManager.get_global_clock()
    last = StateManager.get_last_real_time_ts()
    elapsed = StateManager.elapsed_without_prediction(time.time()) if last else 0.0
    return StateManager.get_global_clock() + elapsed


def _extract_schedule_batch(batch) -> ScheduleBatch:
    if batch.forward_mode.is_extend():
        lengths, prefixes = batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu
        if lengths is None or prefixes is None:
            lengths, prefixes = (
                batch.extend_seq_lens.cpu(),
                batch.extend_prefix_lens.cpu(),
            )
        reqs = [
            ScheduleRequest(int(n), int(prefix))
            for n, prefix in zip(lengths, prefixes, strict=True)
        ]
        is_mixed = bool(
            getattr(batch.forward_mode, "is_mixed", lambda: False)()
        )
        return ScheduleBatch(reqs, forward_mode="mixed" if is_mixed else "extend")
    elif batch.forward_mode.is_decode():
        lengths = batch.seq_lens_cpu
        if lengths is None:
            lengths = batch.seq_lens.cpu()
        reqs = [ScheduleRequest(1, int(n) - 1) for n in lengths]
        return ScheduleBatch(reqs, forward_mode="decode")
    else:
        return ScheduleBatch([])


class ForwardClock:
    def __init__(
        self,
        predictor,
        mode,
        *,
        ignore_cpu_overhead: bool = False,
        pp_rank: int = 0,
        pp_size: int = 1,
        node_rank: int = 0,
    ):
        self.predictor = predictor
        self.mode = mode
        self.ignore_cpu_overhead = ignore_cpu_overhead
        self.pp_rank = int(pp_rank)
        self.pp_size = int(pp_size)
        self.node_rank = int(node_rank)
        self.ready_at = 0.0

    def launch(self, batch, *, upstream_pp: dict | None = None):
        # A blocking prediction consumes part of this device deadline in real time.
        # Sample both monotonic and wall clocks at the SAME instant before
        # prediction so cross-node deadline translation does not double-subtract
        # local predictor execution time.
        if self.mode == SimulationMode.BLOCKING:
            launch_time = time.monotonic()
            launch_wall = time.time()
        else:
            launch_wall = 0.0
        start = time.perf_counter()
        features = _extract_schedule_batch(batch)
        if features.reqs:
            stage_duration = float(
                self.predictor.predict_stage_time(
                    features, pp_rank=self.pp_rank, pp_size=self.pp_size
                )
            )
        else:
            stage_duration = 0.0
        if not math.isfinite(stage_duration) or stage_duration < 0:
            raise ValueError(
                f"Predictor returned invalid stage latency for {features}: {stage_duration}"
            )

        hop_comm = 0.0
        if self.pp_rank > 0 and upstream_pp is not None and features.reqs:
            hop_comm = float(
                self.predictor.predict_pp_comm_time(
                    features,
                    src_stage=self.pp_rank - 1,
                    dst_stage=self.pp_rank,
                    pp_size=self.pp_size,
                )
            )
            if not math.isfinite(hop_comm) or hop_comm < 0:
                raise ValueError(
                    f"Predictor returned invalid PP comm latency for {features}: {hop_comm}"
                )
        cost = time.perf_counter() - start
        StateManager.record_prediction_time(cost)

        if self.mode == SimulationMode.BLOCKING:
            now = launch_time
            now_wall = launch_wall
        else:
            now = _offline_time(self.ignore_cpu_overhead)
            now_wall = 0.0

        input_ready_at = 0.0
        if self.pp_rank > 0 and upstream_pp is not None:
            if (
                self.mode == SimulationMode.BLOCKING
                and int(upstream_pp.get("node_rank", self.node_rank)) != self.node_rank
            ):
                if upstream_pp.get("ready_wall_s") is not None:
                    rem = max(
                        (float(upstream_pp["ready_wall_s"]) - now_wall) + hop_comm, 0.0
                    )
                    input_ready_at = now + rem
                else:
                    input_ready_at = (
                        now
                        + max(float(upstream_pp.get("remaining", 0.0)), 0.0)
                        + hop_comm
                    )
            else:
                input_ready_at = float(upstream_pp["ready_at"]) + hop_comm
        # Transfers for this batch can run while an earlier forward is in flight.
        # On PP stage r > 0, compute also waits for upstream activations + P2P hop.
        load = StateManager.pop_hicache_l2_load_dur()
        load_ready_at = now + load
        effective_ready = max(now, self.ready_at, input_ready_at)
        visible_load = max(load_ready_at - effective_ready, 0.0)
        self.ready_at = max(effective_ready, load_ready_at) + stage_duration

        stage_predictor_metrics: tuple[dict, ...] = ()
        if self.pp_size > 1:
            get_stage_metrics = getattr(
                self.predictor, "get_stage_metrics", self.predictor.get_metrics
            )
            local_stage_m = get_stage_metrics(self.pp_rank) if get_stage_metrics is not self.predictor.get_metrics else self.predictor.get_metrics()
            if self.pp_rank > 0 and upstream_pp is not None:
                upstream_m = tuple(
                    dict(m) for m in upstream_pp.get("stage_predictor_metrics", ())
                )
                if upstream_m or local_stage_m:
                    stage_predictor_metrics = (*upstream_m, dict(local_stage_m))
            elif local_stage_m:
                stage_predictor_metrics = (dict(local_stage_m),)

        if self.pp_rank > 0 and upstream_pp is not None:
            stage_durations = (
                *(float(d) for d in upstream_pp.get("stage_durations", ())),
                stage_duration,
            )
            comm_duration = float(upstream_pp.get("comm_duration", 0.0)) + hop_comm
            total_duration = sum(stage_durations) + comm_duration
            total_pred_cost = float(upstream_pp.get("prediction_cost", 0.0)) + cost
            total_load = max(float(upstream_pp.get("load_duration", 0.0)), load)
            total_visible_load = (
                float(upstream_pp.get("visible_load", 0.0)) + visible_load
            )
        else:
            stage_durations = (stage_duration,)
            comm_duration = 0.0
            total_duration = stage_duration
            total_pred_cost = cost
            total_load = load
            total_visible_load = visible_load

        return ForwardTiming(
            batch=features,
            duration=total_duration,
            ready_at=self.ready_at,
            prediction_cost=total_pred_cost,
            ignore_cpu_overhead=self.ignore_cpu_overhead,
            mode=self.mode,
            load_duration=total_load,
            visible_load=total_visible_load,
            stage_durations=stage_durations,
            comm_duration=comm_duration,
            stage_predictor_metrics=stage_predictor_metrics,
        )

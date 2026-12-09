"""Use the deployment intra-stage TP/EP layout while preserving native PP stages."""

from contextlib import contextmanager
from copy import copy
from typing import TYPE_CHECKING, Any

from msgspec.structs import asdict
from sglang_simulator.utils import get_logger

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = get_logger()

from sglang_simulator.hook import BaseHook


def get_pp_rank_and_size() -> tuple[int, int]:
    """Return the active (pp_rank, pp_size) from SGLang's parallel context."""
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        return int(parallel.pp_rank), int(parallel.pp_size)
    except Exception:
        return 0, 1


def is_pp_rank_zero() -> bool:
    """Return True for single-stage runs or the first pipeline stage."""
    pp_rank, _ = get_pp_rank_and_size()
    return pp_rank == 0


def _check_parallelism(fields: dict[str, Any]) -> None:
    unsupported = [
        f"--{name.replace('_', '-')}={fields[name]}"
        for name in (
            "dp_size",
            "attn_dp_size",
            "attn_cp_size",
            "dcp_size",
            "moe_dp_size",
            "dwdp_size",
        )
        if fields[name] != 1
    ]
    if fields["enable_prefill_cp"]:
        unsupported.append("--enable-prefill-cp")
    pp_size = fields.get("pp_size", 1)
    nnodes = fields.get("nnodes", 1)
    if nnodes != 1 and pp_size % nnodes != 0:
        unsupported.append(f"--nnodes={nnodes} (requires pp_size % nnodes == 0)")
    if unsupported:
        raise NotImplementedError(
            "SGLang Simulator supports single-replica TP/EP and PP (with pp_size % nnodes == 0) only. "
            f"Unsupported parallel options: {', '.join(unsupported)}"
        )


def simulation_server_args(server_args: "ServerArgs") -> "ServerArgs":
    from sglang.srt.arg_groups.fields.parallel import Parallel

    override_kwargs: dict[str, Any] = asdict(server_args)
    _check_parallelism(override_kwargs)
    server_args.resolve_once()
    if server_args.tp_size == 1:
        return server_args
    server_args.check_server_args()
    resolved_server_args: dict[str, Any] = server_args.resolved_dict()
    override_kwargs.update(tp_size=1, ep_size=1)
    # These defaults depend on the deployment width and device memory.
    for field_name in (
        "mem_fraction_static",
        "chunked_prefill_size",
        "page_size",
        "ple_offload_embedding",
        "disable_overlap_schedule",
    ):
        if field_name in resolved_server_args:
            override_kwargs[field_name] = resolved_server_args[field_name]
    override_server_args = type(server_args)(**override_kwargs)
    deployment_parallel = Parallel(
        **{name: resolved_server_args[name] for name in Parallel.__struct_fields__}
    )
    override_server_args._simulator_parallel = deployment_parallel
    logger.info(
        "Simulating deployment TP=%d EP=%d PP=%d with %d scheduler process(es)",
        deployment_parallel.tp_size,
        deployment_parallel.ep_size,
        deployment_parallel.pp_size,
        deployment_parallel.pp_size,
    )
    return override_server_args


@contextmanager
def model_parallel_layout(server_args):
    topology = getattr(server_args, "_simulator_parallel", None)
    if topology is None:
        yield
        return

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    tp, ep = topology.tp_size, topology.ep_size
    fields = dict(
        tp_size=tp, ep_size=ep, moe_ep_size=ep, attn_tp_size=tp, moe_tp_size=tp // ep
    )
    for name, width in (
        ("tp_group", tp),
        ("attn_tp_group", tp),
        ("moe_ep_group", ep),
        ("moe_tp_group", tp // ep),
    ):
        group = copy(getattr(parallel, name))
        group.world_size = width
        group.ranks = list(range(width))
        fields[name] = group
    with parallel.override(**fields):
        yield


def repair_tensor_metadata_module() -> None:
    """Repair ``TensorMetadata.__module__`` when import hooks shift namedtuple frames."""
    import sys

    mod_name = "sglang.srt.distributed.parallel_state"
    mod = sys.modules.get(mod_name)
    tensor_metadata = getattr(mod, "TensorMetadata", None)
    if (
        tensor_metadata is not None
        and getattr(tensor_metadata, "__module__", None) != mod_name
    ):
        tensor_metadata.__module__ = mod_name


class C_GroupCoordinatorHook(BaseHook):
    HOOK_CLASS_NAME = "GroupCoordinator"
    HOOK_MODULE_NAME = "sglang.srt.distributed.parallel_state"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        from sglang_simulator.compat import is_cpu_engine_enabled

        # Import hooks (e.g. RASP agents) can shift sys._getframe depth when
        # collections.namedtuple("TensorMetadata", ...) runs at import time,
        # leaving __module__ == "collections" and breaking PP pickle P2P.
        repair_tensor_metadata_module()

        if not is_cpu_engine_enabled() or getattr(
            target, "_sim_cpu_group_patched", False
        ):
            return
        original_init = target.__init__

        def wrapped_init(self, *args, **kwargs):
            # Multi-rank CPU simulation (e.g. PP stages) communicates over gloo;
            # disable GPU-only device communicators that assume a CUDA device.
            kwargs["use_pynccl"] = False
            kwargs["use_mscclpp"] = False
            kwargs["use_custom_allreduce"] = False
            kwargs["use_quick_allreduce"] = False
            kwargs["use_torch_symm_mem_all_reduce"] = False
            return original_init(self, *args, **kwargs)

        target.__init__ = wrapped_init
        target._sim_cpu_group_patched = True

from functools import wraps

from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager, StateManager
from sglang_simulator.utils import get_logger

logger = get_logger()


class C_UnifiedRadixCacheHook(BaseHook):
    """Drive Unified HiCache storage work from the simulator's logical clock."""

    HOOK_CLASS_NAME = "UnifiedRadixCache"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.unified_radix_cache"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        original_init = target.__init__

        @wraps(original_init)
        def init_cache(self, *args, **kwargs):
            # Apply the target's prefix policy without changing the CPU kernel flags.
            if args:
                params = ConfigManager.target_cache().cache_params(args[0])
                return original_init(self, params, *args[1:], **kwargs)
            if "params" in kwargs:
                kwargs["params"] = ConfigManager.target_cache().cache_params(
                    kwargs["params"]
                )
            return original_init(self, **kwargs)

        target.__init__ = init_cache
        original_check_hicache_events = target.check_hicache_events
        original_init_mamba_path_cap_counts_host = getattr(
            target, "_init_mamba_path_cap_counts_host", None
        )
        original_queue_write_through_backup = getattr(
            target, "_queue_write_through_backup", None
        )
        has_immediate_backup = hasattr(target, "_execute_and_commit_kv_backup")

        def handle_pending_operations(controller):
            if controller is None:
                return
            backup_handler = getattr(controller, "handle_backup_operation", None)
            prefetch_handler = getattr(controller, "handle_prefetch_operation", None)
            if backup_handler is not None:
                backup_handler()
            if prefetch_handler is not None:
                prefetch_handler()

        def wrapped_check_hicache_events(self, *args, **kwargs):
            controller = getattr(self, "cache_controller", None)
            handle_pending_operations(controller)
            result = original_check_hicache_events(self, *args, **kwargs)
            # Unified allocates host pages while draining its scheduler-side
            # control queues. Process those newly admitted reads immediately.
            handle_pending_operations(controller)
            return result

        target.check_hicache_events = wrapped_check_hicache_events

        if original_init_mamba_path_cap_counts_host is not None:

            def wrapped_init_mamba_path_cap_counts_host(self, *args, **kwargs):
                if ConfigManager.mamba_path_cap_counts_host() is False:
                    logger.info(
                        "Skipping mamba_path_cap_counts_host per "
                        "scheduler.mamba_path_cap_counts_host=false"
                    )
                    return
                return original_init_mamba_path_cap_counts_host(self, *args, **kwargs)

            target._init_mamba_path_cap_counts_host = (
                wrapped_init_mamba_path_cap_counts_host
            )

        if original_queue_write_through_backup is not None and has_immediate_backup:

            def wrapped_queue_write_through_backup(self, action, *args, **kwargs):
                if ConfigManager.queue_write_through_backups() is False:
                    if not getattr(self, "_sim_logged_immediate_wt", False):
                        self._sim_logged_immediate_wt = True
                        logger.info(
                            "Executing write-through backups immediately at insert "
                            "time per scheduler.queue_write_through_backups=false"
                        )
                    return self._execute_and_commit_kv_backup(action)
                return original_queue_write_through_backup(
                    self, action, *args, **kwargs
                )

            target._queue_write_through_backup = wrapped_queue_write_through_backup

        original_fence_write_back = getattr(
            target, "_fence_write_back_on_streams", None
        )
        if original_fence_write_back is not None:

            def wrapped_fence_write_back(self, *args, **kwargs):
                with StateManager.hicache_l2_write_back_scope():
                    return original_fence_write_back(self, *args, **kwargs)

            target._fence_write_back_on_streams = wrapped_fence_write_back

        original_writing_check = getattr(target, "writing_check", None)
        if original_writing_check is not None:

            def wrapped_writing_check(self, write_back=False, *args, **kwargs):
                if write_back:
                    with StateManager.hicache_l2_write_back_scope():
                        return original_writing_check(
                            self, write_back=write_back, *args, **kwargs
                        )
                return original_writing_check(
                    self, write_back=write_back, *args, **kwargs
                )

            target.writing_check = wrapped_writing_check

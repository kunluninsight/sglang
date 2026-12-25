from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.utils import get_logger

logger = get_logger()


class C_UnifiedRadixCacheHook(BaseHook):
    """Drive Unified HiCache storage work from the simulator's logical clock."""

    HOOK_CLASS_NAME = "UnifiedRadixCache"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.unified_radix_cache"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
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
                return original_queue_write_through_backup(self, action, *args, **kwargs)

            target._queue_write_through_backup = wrapped_queue_write_through_backup

"""Named vLLM worker RPC; no callable is transmitted through EngineCore IPC."""

from lighthead.integration.runtime_compat import ReferencePrecisionWorkerExtension

EXTENSION_CLASS = 'lighthead.integration.tensor_parallel.worker_rpc.LightHeadTP2WorkerExtension'
METHOD = 'lighthead_tp2_flush_diagnostics'


class LightHeadTP2WorkerExtension(ReferencePrecisionWorkerExtension):
    # vLLM injects this method into its worker class. Import the already
    # installed process-local hook inside the worker, not in the controller.
    def lighthead_tp2_flush_diagnostics(self, reset=False):
        from .live import flush_worker
        return flush_worker(self, reset)


def flush_workers(llm, mode, reset=False):
    replies = llm.collective_rpc(METHOD, timeout=120, args=(bool(reset),))
    if (len(replies) != 2 or sorted(x['rank'] for x in replies) != [0, 1]
            or any(x['mode'] != mode for x in replies)):
        raise RuntimeError(f'invalid TP2 flush replies: {replies}')
    if reset and any(x['scope'] != 'timed_waves' for x in replies):
        raise RuntimeError('counter reset failed')
    return replies

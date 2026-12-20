"""Opt-in TP2 startup observations. No CUDA events or extra device synchronization."""
import functools
import json
import sys
import time
from collections import Counter
from pathlib import Path


def append_record(path, record):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def phase(root, event, **fields):
    append_record(Path(root) / "startup_phases.jsonl",
                  dict(event=event, timestamp_ns=time.time_ns(), **fields))


class ReplayTracker:
    """Count Python-level replay calls, not CUDA kernels or device-side graphs."""
    def __init__(self, graph_type):
        self.calls = Counter()
        self.status = "unavailable"
        try:
            old = graph_type.replay

            @functools.wraps(old)
            def replay(graph, *args, **kwargs):
                result = old(graph, *args, **kwargs)
                caller = sys._getframe(1)
                module = caller.f_globals.get("__name__", "unknown")
                self.calls[f"{module}:{caller.f_code.co_name}"] += 1
                return result

            graph_type.replay = replay
            self.status = "python_replay_calls"
        except (AttributeError, TypeError) as exc:
            self.status = f"unavailable: {exc}"

    def take(self):
        result = dict(self.calls)
        self.calls.clear()
        return result


class RankDiagnostics:
    def __init__(self, torch, root):
        self.torch = torch
        self.root = Path(root)
        self.tracker = ReplayTracker(torch.cuda.CUDAGraph)
        self.model_execute_calls = 0
        self.flush_index = 0

    def snapshot(self, rank, stage, *, flush=False, **fields):
        cuda = self.torch.cuda
        record = dict(timestamp_ns=time.time_ns(), rank=rank, stage=stage,
                      replay_tracker=self.tracker.status, **fields)
        try:
            device = cuda.current_device()
            free, total = cuda.mem_get_info(device)
            stats = cuda.memory_stats(device)
            record.update(device=device,
                          gpu_uuid=str(getattr(cuda.get_device_properties(device), "uuid", "unknown")),
                          allocated_bytes=cuda.memory_allocated(device),
                          reserved_bytes=cuda.memory_reserved(device),
                          peak_allocated_bytes=cuda.max_memory_allocated(device),
                          peak_reserved_bytes=cuda.max_memory_reserved(device),
                          free_bytes=free, total_bytes=total)
            for key in ("inactive_split_bytes.all.current", "num_alloc_retries",
                        "num_ooms", "num_device_alloc", "num_device_free"):
                if key in stats:
                    record[key] = stats[key]
        except (RuntimeError, AttributeError) as exc:
            record["memory_error"] = str(exc)
        if flush:
            record.update(flush_index=self.flush_index,
                          model_execute_calls=self.model_execute_calls,
                          python_graph_replays=self.tracker.take())
            self.flush_index += 1
            self.model_execute_calls = 0
        append_record(self.root / f"startup_rank{rank}.jsonl", record)
        return record

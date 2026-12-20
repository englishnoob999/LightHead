"""CPU tests for the opt-in startup measurement and reporting contracts."""
import csv
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lighthead.integration.startup_diagnostics import RankDiagnostics, ReplayTracker, append_record
from lighthead.research.startup_diagnostics import (
    GPU_FIELDS, collect, gpu_monitor, gpu_samples, gpu_window, summarize)


class Graph:
    def replay(self, v=1):
        return v


class StartupDiagnosticsTests(unittest.TestCase):
    def test_replay_tracking_preserves_return_and_resets(self):
        class LocalGraph(Graph):
            pass
        tracker = ReplayTracker(LocalGraph)
        self.assertEqual(tracker.status, "python_replay_calls")
        self.assertEqual(LocalGraph().replay(73), 73)
        self.assertEqual(sum(tracker.take().values()), 1)
        self.assertEqual(tracker.take(), {})
        self.assertEqual(Graph().replay(), 1)

    def test_rank_memory_snapshot_no_sync(self):
        class LocalGraph(Graph):
            pass
        cuda = SimpleNamespace(CUDAGraph=LocalGraph, current_device=lambda: 0,
            mem_get_info=lambda d: (150, 200), memory_stats=lambda d: {"num_ooms": 0},
            get_device_properties=lambda d: SimpleNamespace(uuid="GPU-test"),
            memory_allocated=lambda d: 30, memory_reserved=lambda d: 50,
            max_memory_allocated=lambda d: 40, max_memory_reserved=lambda d: 60)
        with TemporaryDirectory() as root:
            diag = RankDiagnostics(SimpleNamespace(cuda=cuda), root)
            diag.snapshot(1, "qualification_start")
            diag.model_execute_calls = 5
            LocalGraph().replay()
            r = diag.snapshot(1, "flush", flush=True, reset=True)
            self.assertEqual(r["allocated_bytes"], 30)
            self.assertEqual(r["model_execute_calls"], 5)
            self.assertEqual(sum(r["python_graph_replays"].values()), 1)
            self.assertEqual(r["flush_index"], 0)
            self.assertEqual(diag.snapshot(1, "flush", flush=True)["flush_index"], 1)
            self.assertEqual(diag.model_execute_calls, 0)
            self.assertEqual(len(Path(root, "startup_rank1.jsonl").read_text().splitlines()), 3)

    def test_monitor_is_opt_in_and_missing_nvidia_smi_is_nonfatal(self):
        with TemporaryDirectory() as root:
            with patch("subprocess.Popen", side_effect=FileNotFoundError("nvidia-smi")) as popen:
                with gpu_monitor(root, False):
                    pass
                popen.assert_not_called()
                with gpu_monitor(root, True):
                    pass
            status = json.loads(Path(root, "gpu_telemetry_status.json").read_text())
            self.assertIn("nvidia-smi", status["error"])

    def test_summary_aligns_rank_flush_and_gpu_window(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            session = root / "engines" / "speed1"
            session.mkdir(parents=True)
            (root / "manifest.json").write_text(json.dumps(dict(startup_diagnostics=True,
                jobs=[dict(engine_log="engines/speed1/worker.log")])))
            (session / "worker.log").write_text("not a graph message\nCapturing CUDA graphs\n")
            phases = session / "startup_phases.jsonl"
            start_ns = int(datetime(2026, 12, 20, 3, 0, 0).timestamp()*1e9)
            for e in (dict(event="engine_start", mode="speed"),
                      dict(event="wave_start", c=64, wave=0),
                      dict(event="wave_end", c=64, wave=0, seconds=1, tokens=64, flush_index=1),
                      dict(event="wave_start", c=64, wave=1),
                      dict(event="wave_end", c=64, wave=1, seconds=1, tokens=128, flush_index=2)):
                start_ns += 1_000_000_000
                append_record(phases, dict(e, timestamp_ns=start_ns))
            for rank in (0, 1):
                for ix in (0, 1, 2):
                    append_record(session / f"startup_rank{rank}.jsonl",
                        dict(rank=rank, stage="flush", flush_index=ix,
                             replay_tracker="python_replay_calls", model_execute_calls=ix*4,
                             python_graph_replays={"vllm.graph:run": ix*2, "lighthead.graph:replay": ix}))
            with (session / "gpu_telemetry.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(GPU_FIELDS)
                w.writerow(["2026/12/20 03:00:04.500", "0", "GPU-test", "P0", "1500", "9000",
                            "60", "250", "99", "90", "30000", "18000", "48000"])
                w.writerow(["2026/12/20 03:00:06.000", "0", "GPU-test", "P0", "1000", "9000",
                            "61", "N/A", "90", "90", "30000", "18000", "48000"])
            wave, memory, gpu = summarize(root)
            self.assertEqual(len(wave), 4)
            measured = [r for r in wave if r["wave"] == 1]
            self.assertEqual([r["vllm_python_replays"] for r in measured], [4,4])
            self.assertEqual(len(memory), 6)
            self.assertEqual(len(gpu), 1)
            self.assertEqual(gpu[0]["wave"], 1)
            self.assertEqual(gpu[0]["clocks.sm_mean"], 1500)
            self.assertTrue((root / "startup_waves.csv").exists())
            self.assertIn("Capturing CUDA graphs", (session / "graph_log.txt").read_text())

    def test_parser_and_cache_override_opt_in(self):
        from lighthead.research.serving_eval import parser
        a = parser(False).parse_args([])
        self.assertFalse(a.startup_diagnostics)
        self.assertIsNone(a.native_cache_dir)
        a = parser(False).parse_args(["--startup-diagnostics", "--native-cache-dir", "new-native"])
        self.assertTrue(a.startup_diagnostics)
        self.assertEqual(a.native_cache_dir, Path("new-native"))


if __name__ == "__main__":
    unittest.main()

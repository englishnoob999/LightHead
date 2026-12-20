"""External NVIDIA telemetry and summaries for TP2 startup diagnostics."""
import argparse
import csv
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

from lighthead.utils.common import write, csvwrite

GPU_FIELDS = ("timestamp", "index", "uuid", "pstate", "clocks.sm", "clocks.mem",
              "temperature.gpu", "power.draw", "utilization.gpu",
              "utilization.memory", "memory.used", "memory.free", "memory.total")
GPU_NUMERIC = GPU_FIELDS[4:]


@contextmanager
def gpu_monitor(root, enabled, interval_ms=250):
    """One nvidia-smi process per engine, outside the engine/worker process."""
    if not enabled:
        yield
        return
    root = Path(root)
    metadata = dict(fields=list(GPU_FIELDS), interval_ms=interval_ms,
                    scope="all GPUs visible to nvidia-smi; physical UUID/index")
    proc = None
    with (root / "gpu_telemetry.csv").open("w", encoding="utf-8", newline="") as out, \
         (root / "gpu_telemetry.stderr.log").open("w", encoding="utf-8") as err:
        csv.writer(out).writerow(GPU_FIELDS)
        out.flush()
        try:
            proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
                 "--format=csv,noheader,nounits", f"--loop-ms={interval_ms}"],
                stdout=out, stderr=err)
        except OSError as exc:
            metadata["error"] = str(exc)
        try:
            yield
        finally:
            if proc is not None:
                metadata["exited_early"] = proc.poll() is not None
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                metadata["returncode"] = proc.returncode
            write(root / "gpu_telemetry_status.json", metadata)


def records(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def gpu_samples(path):
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                stamp = row["timestamp"].strip()
                dt = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f" if "." in stamp else "%Y/%m/%d %H:%M:%S")
                row = {k: v.strip() for k, v in row.items() if k is not None and v is not None}
                row["timestamp_ns"] = int(dt.timestamp() * 1e9)
            except (ValueError, KeyError, AttributeError):
                # Loop mode can emit asynchronous Xid/ECC messages. Keep raw file.
                continue
            rows.append(row)
    return rows


def replay_totals(calls):
    result = dict(vllm_python_replays=0, lighthead_python_replays=0, other_python_replays=0)
    for name, count in calls.items():
        key = ("vllm_python_replays" if name.startswith("vllm.")
               else "lighthead_python_replays" if name.startswith("lighthead.")
               else "other_python_replays")
        result[key] += count
    return result


def windows(phases):
    starts = {}
    for e in phases:
        if e["event"] not in ("wave_start", "wave_end"):
            continue
        key = (e["c"], e["wave"])
        if e["event"] == "wave_start":
            starts[key] = e
        elif key in starts:
            yield starts.pop(key), e


def gpu_window(samples, start, end):
    grouped = {}
    for row in samples:
        if start <= row["timestamp_ns"] <= end:
            grouped.setdefault(row.get("uuid", "unknown"), []).append(row)
    for uuid, batch in sorted(grouped.items()):
        result = dict(gpu_uuid=uuid, gpu_index=batch[0].get("index"), gpu_samples=len(batch),
                      pstate=";".join(sorted({row.get("pstate", "") for row in batch})))
        for key in GPU_NUMERIC:
            vals = []
            for row in batch:
                try:
                    vals.append(float(row.get(key, "")))
                except (ValueError, TypeError):
                    pass
            if vals:
                result[key + "_mean"] = statistics.mean(vals)
                result[key + "_min"] = min(vals)
                result[key + "_max"] = max(vals)
        yield result


def collect(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("startup_diagnostics"):
        raise ValueError(f"{root}: run benchmark_speed.py with --startup-diagnostics first")
    wave_rows, memory_rows, gpu_rows = [], [], []
    sessions = sorted({(root / j["engine_log"]).parent for j in manifest["jobs"]})
    for session in sessions:
        phases = records(session / "startup_phases.jsonl")
        if not phases:
            continue
        name = str(session.relative_to(root))
        mode = phases[0]["mode"]
        origin_ns = phases[0]["timestamp_ns"]
        samples = gpu_samples(session / "gpu_telemetry.csv")
        rank_data = {}
        for path in sorted(session.glob("startup_rank*.jsonl")):
            data = records(path)
            if not data:
                continue
            rank_data[data[0]["rank"]] = data
            for record in data:
                clean = {k: v for k, v in record.items() if k not in ("python_graph_replays",)}
                if "python_graph_replays" in record and record.get("replay_tracker") == "python_replay_calls":
                    clean.update(replay_totals(record["python_graph_replays"]))
                memory_rows.append(dict(engine=name, mode=mode,
                    engine_elapsed_ms=(record["timestamp_ns"] - origin_ns) / 1e6
                        if "timestamp_ns" in record else None, **clean))
        for start, end in windows(phases):
            common = dict(engine=name, mode=mode, c=end["c"], wave=end["wave"],
                          warmup=end["wave"] == 0, seconds=end["seconds"],
                          tokens=end["tokens"], tok_s=end["tokens"] / end["seconds"])
            # Worker flush records are timestamped after generation returns.
            # The driver attaches a flush_index to each wave end after RPC.
            for rank, data in sorted(rank_data.items()):
                snap = next((r for r in data if r.get("flush_index") == end.get("flush_index")
                             and "flush_index" in r and "flush_index" in end), {})
                row = dict(common, rank=rank, replay_tracker=snap.get("replay_tracker"),
                           model_execute_calls=snap.get("model_execute_calls"))
                if snap.get("replay_tracker") == "python_replay_calls":
                    row.update(replay_totals(snap.get("python_graph_replays", {})))
                wave_rows.append(row)
            if not rank_data:
                wave_rows.append(common)
            for sample in gpu_window(samples, start["timestamp_ns"], end["timestamp_ns"]):
                gpu_rows.append(dict(common, **sample))
        # Keep graph/JIT/allocator observations verbatim, with log line numbers.
        log = session / "worker.log"
        pattern = re.compile(r"CUDA graphs?|cudagraph|CUDA Graph|JIT|KV [Cc]ache|(?:allocation failed with )?OOM|Native discovery|Native hits=", re.I)
        if log.is_file():
            with log.open(encoding="utf-8", errors="replace") as src, (session / "graph_log.txt").open("w", encoding="utf-8") as dst:
                for n, line in enumerate(src, 1):
                    if pattern.search(line):
                        dst.write(f"{n}: {line}")
    return wave_rows, memory_rows, gpu_rows


def summarize(root):
    wave, memory, gpu = collect(root)
    csvwrite(Path(root) / "startup_waves.csv", wave)
    csvwrite(Path(root) / "startup_memory.csv", memory)
    csvwrite(Path(root) / "startup_gpu_waves.csv", gpu)
    stages = []
    starts = {}
    for r in memory:
        stage = r["stage"]
        kind = "qualification" if stage.startswith("qualification_") else "shape" if stage.startswith("shape_") else None
        if kind is None or "timestamp_ns" not in r:
            continue
        key = (r["engine"], r["rank"], kind, r.get("m"))
        if stage.endswith("_start"):
            starts[key] = r
        elif key in starts and stage in ("qualification_end", "shape_ready"):
            first = starts.pop(key)
            row = dict(engine=r["engine"], mode=r["mode"], rank=r["rank"], stage=kind,
                       m=r.get("m"), milliseconds=(r["timestamp_ns"]-first["timestamp_ns"])/1e6,
                       fresh_ms=r.get("fresh_ms"))
            for field in ("allocated_bytes", "reserved_bytes", "free_bytes", "num_alloc_retries", "num_ooms"):
                if field in r and field in first:
                    row[field+"_delta"] = r[field]-first[field]
            stages.append(row)
    csvwrite(Path(root) / "startup_stages.csv", stages)
    return wave, memory, gpu


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args()
    rows = []
    for root in a.runs:
        wave, memory, gpu = summarize(root)
        if not wave:
            p.error(f"{root}: no completed diagnostic waves")
        with (root / "speed.csv").open(encoding="utf-8", newline="") as f:
            speed = list(csv.DictReader(f))
        for row in speed:
            rows.append(dict(run=str(root), c=row["c"], mode=row["mode"], tok_s=row["tok_s"],
                             native_hit=row.get("native_cache_hit_ms", ""),
                             native_fresh=row.get("native_fresh_ms", "")))
        print(f"{root}: {len(wave)} rank/wave rows, {len(memory)} memory snapshots, {len(gpu)} GPU/wave rows", file=sys.stderr)
        if not gpu:
            print(f"{root}: GPU telemetry unavailable; check gpu_telemetry.stderr.log and gpu_telemetry_status.json", file=sys.stderr)
    if not rows:
        p.error("no throughput rows")
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()

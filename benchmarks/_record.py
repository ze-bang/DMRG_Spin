"""Shared by the benchmark scripts: the machine and code description of a record, and appending it to a JSONL file."""
import json
import os
import platform
import resource
import time


def machine(threads):
    cpu = "?"
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), "?")
    except OSError:
        pass
    return {"cpu": cpu, "cpus_available": len(os.sched_getaffinity(0)), "threads": threads,
            "python": platform.python_version(), "batch_job": os.environ.get("SLURM_JOB_ID")}


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2      # ru_maxrss is in KiB on Linux


def append(path, rec):
    rec = dict(rec, written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "sweeps"}, default=str), flush=True)

"""Deterministic thousand-camp benchmark and whole-vs-split budget measurement.

The acceptance budget is explicit: for ~1000 camps the split-batch engine's wall
time and Python peak allocation must not exceed the original whole-batch measured
values (a configurable tolerance covers scheduler/noise).  Measurements use fresh
runtime instances and cold caches so the comparison is fair.
"""

from __future__ import annotations

import json
import os
import random
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from stargaze_camp_rank.batch_recommend.contracts import BatchBudgetReport

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SRC_ROOT = _PROJECT_ROOT / "src"


def iso_utc(epoch_seconds: int) -> str:
    return datetime.fromtimestamp(int(epoch_seconds), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def generate_benchmark_expedition() -> dict[str, Any]:
    return {
        "expedition_id": "EXP-BENCH-1000",
        "observer_name": "benchmark",
        "max_bortle_class": 4,
        "aperture_mm": 130,
        "preferred_terrains": ["alpine", "desert", "plateau", "coastal"],
        "obs_start_utc": "2026-12-06T13:30:00Z",
        "obs_end_utc": "2026-12-06T21:00:00Z",
        "slate_size": 12,
    }


def generate_benchmark_camps(n: int = 1000, seed: int = 20261209) -> list[dict[str, Any]]:
    """Generate ``n`` deterministic, valid camps spread across four terrains."""
    rng = random.Random(seed)
    terrains = ("alpine", "desert", "plateau", "coastal")
    base = 1796562000  # 2026-12-06T13:00:00Z
    camps: list[dict[str, Any]] = []
    for i in range(n):
        terrain = terrains[i % 4]
        bortle = (1, 2, 2, 3, 4)[i % 5]
        moon_start = base + rng.randint(-1800, 3600)
        moon_end = base + rng.randint(24000, 32400)
        clear_start = base + rng.randint(0, 5400)
        clear_end = base + rng.randint(20000, 32400)
        camps.append(
            {
                "camp_id": f"CAMP-BENCH-{i:04d}",
                "name": f"benchmark camp {i:04d}",
                "terrain": terrain,
                "bortle_class": bortle,
                "sqm_mag": round(21.0 + rng.random() * 1.4, 3),
                "cloud_cover_idx": round(rng.random() * 0.3, 3),
                "seeing_arcsec": round(0.8 + rng.random() * 1.2, 3),
                "horizon_clearance_deg": round(60.0 + rng.random() * 30.0, 1),
                "wind_gust_mps": round(2.0 + rng.random() * 5.0, 2),
                "moonset_start_utc": iso_utc(moon_start),
                "moonset_end_utc": iso_utc(moon_end),
                "clear_start_utc": iso_utc(clear_start),
                "clear_end_utc": iso_utc(clear_end),
                "elevation_m": 500 + (i * 37) % 4000,
            }
        )
    return camps


def _measure_call(fn: Callable[[], Any]) -> dict[str, Any]:
    """Measure wall time and tracemalloc peak for one cold call."""
    tracemalloc.start()
    started = time.perf_counter()
    output = fn()
    elapsed = time.perf_counter() - started
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    slate = None
    if isinstance(output, dict):
        slate = len(output.get("moonset_rerank", {}).get("final_slate", []))
    return {
        "elapsed_sec": round(elapsed, 6),
        "tracemalloc_peak_mib": round(peak_bytes / (1024 * 1024), 4),
        "process_peak_rss_kb": rss_kb,
        "final_slate_count": slate,
    }


def _fresh_runtime(tmp_dir: Path):
    from stargaze_camp_rank.cli import StargazeRankRuntime

    return StargazeRankRuntime(db_path=tmp_dir / "bench.sqlite3")


def measure_whole_batch(
    n: int = 1000,
    seed: int = 20261209,
    *,
    camps: list[dict[str, Any]] | None = None,
    expedition: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Cold measurement of the original whole-batch pipeline."""
    exp = expedition or generate_benchmark_expedition()
    camp_payload = camps if camps is not None else generate_benchmark_camps(n, seed)
    with tempfile.TemporaryDirectory(prefix="scr-whole-") as tmp:
        runtime = _fresh_runtime(Path(tmp))
        metrics = _measure_call(
            lambda: runtime.execute_ranking_pipeline(exp, camp_payload)
        )
        metrics["mode"] = "whole_batch"
        metrics["n_camps"] = len(camp_payload)
        return metrics


def measure_split_batch(
    n: int = 1000,
    batch_size: int = 64,
    order: str = "input",
    seed: int = 20261209,
    shuffle_seed: int = 20261209,
    *,
    camps: list[dict[str, Any]] | None = None,
    expedition: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Cold measurement of the split-batch consensus pipeline."""
    exp = expedition or generate_benchmark_expedition()
    camp_payload = camps if camps is not None else generate_benchmark_camps(n, seed)
    with tempfile.TemporaryDirectory(prefix="scr-batch-") as tmp:
        runtime = _fresh_runtime(Path(tmp))
        metrics = _measure_call(
            lambda: runtime.execute_batched_ranking_pipeline(
                exp,
                camp_payload,
                batch_size=batch_size,
                batch_order=order,
                shuffle_seed=shuffle_seed,
            )
        )
        metrics["mode"] = "split_batch"
        metrics["n_camps"] = len(camp_payload)
        metrics["batch_size"] = batch_size
        metrics["order"] = order
        return metrics


def run_budget_benchmark(
    n: int = 1000,
    batch_size: int = 64,
    order: str = "input",
    *,
    tolerance: float = 0.0,
    seed: int = 20261209,
) -> BatchBudgetReport:
    """Run whole vs split measurements and enforce the measured-value budget.

    ``tolerance`` (default ``0``) permits a fractional overage for noisy CI; the
    task requirement is that split-batch resources are capped by the whole-batch
    measured values, and the implementation is designed to stay at or below them.
    """
    camps = generate_benchmark_camps(n, seed)
    expedition = generate_benchmark_expedition()
    whole = measure_whole_batch(n, seed, camps=camps, expedition=expedition)
    batched = measure_split_batch(
        n, batch_size=batch_size, order=order, seed=seed,
        camps=camps, expedition=expedition,
    )

    time_ratio = batched["elapsed_sec"] / max(whole["elapsed_sec"], 1e-9)
    alloc_ratio = batched["tracemalloc_peak_mib"] / max(whole["tracemalloc_peak_mib"], 1e-9)
    rss_ratio = None
    if whole.get("process_peak_rss_kb") and batched.get("process_peak_rss_kb"):
        # Same-process ru_maxrss is a monotone high-water mark; only report the ratio.
        rss_ratio = batched["process_peak_rss_kb"] / max(whole["process_peak_rss_kb"], 1)

    time_ok = time_ratio <= 1.0 + tolerance
    mem_ok = alloc_ratio <= 1.0 + tolerance
    return BatchBudgetReport(
        n_camps=n,
        batch_size=batch_size,
        order=order,
        whole=whole,
        batched=batched,
        time_ratio=time_ratio,
        peak_alloc_ratio=alloc_ratio,
        process_rss_ratio=rss_ratio,
        time_within_budget=time_ok,
        memory_within_budget=mem_ok,
        within_budget=(time_ok and mem_ok),
        tolerance=tolerance,
    )


def _run_bench_worker(
    mode: str,
    n: int,
    batch_size: int,
    order: str,
    seed: int,
    repeats: int,
) -> dict[str, Any]:
    """Run the bench worker in fresh interpreters and return best-time / max-RSS."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SRC_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    best_elapsed = float("inf")
    max_rss_kb = 0
    last: dict[str, Any] = {}
    for _ in range(max(1, repeats)):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "stargaze_camp_rank.batch_recommend.bench_worker",
                "--mode",
                mode,
                "--camps",
                str(n),
                "--batch-size",
                str(batch_size),
                "--order",
                order,
                "--seed",
                str(seed),
            ],
            cwd=str(_PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        line = proc.stdout.strip().splitlines()[-1]
        data = json.loads(line)
        last = data
        best_elapsed = min(best_elapsed, float(data["elapsed_sec"]))
        max_rss_kb = max(max_rss_kb, int(data["peak_rss_kb"]))
    return {
        "mode": mode,
        "elapsed_sec": round(best_elapsed, 6),
        "peak_rss_kb": max_rss_kb,
        "peak_rss_mib": round(max_rss_kb / 1024.0, 3),
        "final_slate_count": last.get("final_slate_count"),
        "repeats": repeats,
        "measurement": "fresh_subprocess_wall_time_and_ru_maxrss",
    }


def run_isolated_budget_benchmark(
    n: int = 1000,
    batch_size: int = 64,
    order: str = "input",
    *,
    seed: int = 20261209,
    repeats: int = 3,
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Authoritative budget report: whole and split modes measured in separate processes."""
    whole = _run_bench_worker("whole", n, batch_size, order, seed, repeats)
    batched = _run_bench_worker("batch", n, batch_size, order, seed, repeats)
    time_ratio = batched["elapsed_sec"] / max(whole["elapsed_sec"], 1e-9)
    rss_ratio = batched["peak_rss_kb"] / max(whole["peak_rss_kb"], 1)
    time_ok = time_ratio <= 1.0 + tolerance
    memory_ok = rss_ratio <= 1.0 + tolerance
    return {
        "n_camps": n,
        "batch_size": batch_size,
        "order": order,
        "tolerance": tolerance,
        "repeats": repeats,
        "whole_batch": whole,
        "split_batch": batched,
        "ratios": {
            "elapsed_sec_split_over_whole": round(time_ratio, 6),
            "peak_rss_split_over_whole": round(rss_ratio, 6),
        },
        "budget": {
            "time_limit_sec": whole["elapsed_sec"],
            "memory_limit_peak_rss_kb": whole["peak_rss_kb"],
            "time_within_budget": time_ok,
            "memory_within_budget": memory_ok,
            "within_budget": time_ok and memory_ok,
        },
    }

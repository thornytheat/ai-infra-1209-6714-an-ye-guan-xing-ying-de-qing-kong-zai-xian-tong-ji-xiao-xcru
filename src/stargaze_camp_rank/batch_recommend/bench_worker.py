"""Subprocess worker for clean per-mode benchmark measurements.

Run as ``python -m stargaze_camp_rank.batch_recommend.bench_worker --mode whole|batch``;
emits one JSON object with wall time and the process peak RSS (ru_maxrss), which is
an independent high-water mark per fresh interpreter.
"""

from __future__ import annotations

import argparse
import json
import resource
import tempfile
import time
from pathlib import Path

from stargaze_camp_rank.batch_recommend.benchmark import (
    generate_benchmark_camps,
    generate_benchmark_expedition,
)


def run_worker(mode: str, n: int, batch_size: int, order: str, seed: int) -> dict:
    from stargaze_camp_rank.cli import StargazeRankRuntime

    expedition = generate_benchmark_expedition()
    camps = generate_benchmark_camps(n, seed)
    with tempfile.TemporaryDirectory(prefix=f"scr-bench-{mode}-") as tmp:
        runtime = StargazeRankRuntime(db_path=Path(tmp) / "worker.sqlite3")
        # Warm up policy seed / module import costs are excluded by timing the call.
        if mode == "whole":
            started = time.perf_counter()
            out = runtime.execute_ranking_pipeline(expedition, camps)
        elif mode == "batch":
            started = time.perf_counter()
            out = runtime.execute_batched_ranking_pipeline(
                expedition,
                camps,
                batch_size=batch_size,
                batch_order=order,
                shuffle_seed=seed,
            )
        else:
            raise ValueError(f"unknown mode {mode}")
        elapsed = time.perf_counter() - started
        return {
            "mode": mode,
            "n_camps": n,
            "batch_size": batch_size,
            "order": order,
            "elapsed_sec": round(elapsed, 6),
            "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "final_slate_count": len(out["moonset_rerank"]["final_slate"]),
            "config_hash": out["config_hash"],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch benchmark worker")
    parser.add_argument("--mode", choices=["whole", "batch"], required=True)
    parser.add_argument("--camps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--order", default="input")
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    print(json.dumps(run_worker(args.mode, args.camps, args.batch_size, args.order, args.seed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

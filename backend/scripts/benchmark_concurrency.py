"""Measures the wall-clock effect of parallelizing per-passage grading and
per-variant retrieval (see agents/grader.py and agents/retriever.py).

This does NOT call a real LLM provider or a real Qdrant instance -- it
stands in a fixed, measured delay for "one network round trip" and compares
running N of them sequentially vs. through a small thread pool, which is
exactly the shape of the real change (one blocking I/O call per passage /
per query variant, previously issued one at a time). Run it yourself to get
numbers for *your* deployment's real round-trip latency:

    python -m scripts.benchmark_concurrency --calls 4 --latency-ms 400
    python -m scripts.benchmark_concurrency --calls 4 --latency-ms 400 --workers 4

The reported speedup is the mechanical result of Amdahl's law for
embarrassingly-parallel I/O-bound work: N sequential round trips of L
seconds each take ~N*L seconds; N round trips through a pool of W>=N
workers take ~L seconds (plus thread-pool overhead, which this script also
reports). Your actual production speedup will be smaller than the
theoretical N*L -> L bound above once real network jitter, provider rate
limiting, and thread-pool overhead are accounted for -- use this script
against your own configured providers/timeouts to get a defensible number
before citing it anywhere (e.g. a resume bullet).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import time


def _simulate_round_trip(latency_seconds: float) -> float:
    """Stands in for one blocking network call (an LLM grading call, a
    vector-store search). time.sleep() releases the GIL for its duration,
    same as a real blocking socket read would -- so this is a faithful
    stand-in for measuring the *concurrency* benefit in isolation, without
    needing real credentials or a running Qdrant instance to reproduce it.
    """
    started = time.perf_counter()
    time.sleep(latency_seconds)
    return time.perf_counter() - started


def run_sequential(calls: int, latency_seconds: float) -> float:
    started = time.perf_counter()
    for _ in range(calls):
        _simulate_round_trip(latency_seconds)
    return time.perf_counter() - started


def run_concurrent(calls: int, latency_seconds: float, workers: int) -> float:
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_simulate_round_trip, [latency_seconds] * calls))
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=4, help="number of independent calls (e.g. top_k_after_rerank)")
    parser.add_argument("--latency-ms", type=float, default=400.0, help="simulated per-call round-trip latency")
    parser.add_argument("--workers", type=int, default=4, help="thread pool size (grading_max_workers / retrieval_max_workers)")
    args = parser.parse_args()

    latency_seconds = args.latency_ms / 1000.0

    sequential = run_sequential(args.calls, latency_seconds)
    concurrent = run_concurrent(args.calls, latency_seconds, args.workers)
    speedup = sequential / concurrent if concurrent else float("inf")
    reduction_pct = (1 - concurrent / sequential) * 100 if sequential else 0.0

    print(f"calls={args.calls} simulated_latency_ms={args.latency_ms} workers={args.workers}")
    print(f"sequential: {sequential * 1000:.1f} ms")
    print(f"concurrent: {concurrent * 1000:.1f} ms")
    print(f"speedup: {speedup:.2f}x  (latency reduced {reduction_pct:.1f}%)")


if __name__ == "__main__":
    main()

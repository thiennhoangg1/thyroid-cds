"""Async load test for the risk API.

Usage:  python scripts/loadtest.py --url http://127.0.0.1:8000 --requests 2000 --concurrency 20
Payloads are synthetic (randomised clinical inputs), not patient records.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time

import httpx


def payload(rng: random.Random) -> dict:
    return {
        "tsh": round(10 ** rng.uniform(-1.5, 1.5), 3), "prev_tsh": rng.choice([None, round(10 ** rng.uniform(-1, 1.3), 3)]),
        "days_since_prev_tsh": rng.uniform(7, 400), "n_prior_tsh": rng.randint(0, 20),
        "free_t4": rng.choice([None, round(rng.uniform(0.5, 2.5), 2)]), "current_dose_mcg": rng.choice([25, 50, 75, 100, 125, 150]),
        "weeks_since_dose_change": rng.choice([None, rng.uniform(1, 100)]), "age": rng.randint(18, 95),
        "female": rng.random() < 0.6, "outpatient": rng.random() < 0.5, "rx_ppi": rng.random() < 0.2,
    }


async def run(url: str, n: int, conc: int, warmup: int, seed: int) -> dict:
    rng = random.Random(seed)
    bodies = [payload(rng) for _ in range(n)]
    lat: list[float] = []
    errors = 0
    limits = httpx.Limits(max_connections=conc, max_keepalive_connections=conc)
    async with httpx.AsyncClient(base_url=url, limits=limits, timeout=30) as client:
        for b in bodies[:warmup]:
            (await client.post("/predict", json=b)).raise_for_status()
        queue: asyncio.Queue = asyncio.Queue()
        for b in bodies:
            queue.put_nowait(b)

        async def worker():
            nonlocal errors
            while not queue.empty():
                b = queue.get_nowait()
                t0 = time.perf_counter()
                r = await client.post("/predict", json=b)
                lat.append((time.perf_counter() - t0) * 1000)
                errors += r.status_code != 200

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(conc)))
        wall = time.perf_counter() - t0
    q = statistics.quantiles(lat, n=100, method="inclusive")
    return {"requests": n, "concurrency": conc, "errors": errors, "wall_seconds": round(wall, 3),
            "throughput_rps": round(n / wall, 1), "p50_ms": round(q[49], 2), "p95_ms": round(q[94], 2),
            "p99_ms": round(q[98], 2), "max_ms": round(max(lat), 2), "mean_ms": round(statistics.mean(lat), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional JSON output path")
    a = ap.parse_args()
    res = asyncio.run(run(a.url, a.requests, a.concurrency, a.warmup, a.seed))
    print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()

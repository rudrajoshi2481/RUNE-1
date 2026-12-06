"""Thousands-of-users async load generator.

Realistic pacing mode: each simulated user clicks every `pacing` seconds
(jittered) — 2000 users at 10s pacing ≈ 200 rps aggregate, the honest
human-scale translation of "2000 concurrent users".

Traffic mix includes branch requests with varying exclude_types lengths
(0-40 nodes already on canvas) to probe whether workflow size affects cost.

Usage: .venv/bin/python trash/stress_scale.py --port 8312 --users 2000 --pacing 10 --duration 45 --worker-id 0 --procs 1
"""

import argparse
import asyncio
import json
import random
import time

import httpx


def percentile(vals, p):
    if not vals:
        return 0.0
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(len(vals) * p))]


async def user_loop(uid, port, sources, weights, pairs, pacing, duration, results, client):
    rng = random.Random(hash(uid) & 0xFFFF)
    base = f"http://localhost:{port}"
    deadline = time.time() + duration
    # desynchronize users so they don't thundering-herd in lockstep
    await asyncio.sleep(rng.random() * pacing)
    while time.time() < deadline:
        t0 = time.perf_counter()
        kind = "suggest"
        err = False
        try:
            roll = rng.random()
            src = rng.choices(sources, weights=weights)[0]
            if roll < 0.80:
                # next-node or branch (branch = nonzero exclude list).
                # exclude length scales with hypothetical workflow size 0-40.
                n_excl = rng.choice([0, 0, 0, 2, 5, 10, 20, 40])
                excl = rng.sample(sources, min(n_excl, len(sources))) if n_excl else []
                r = await client.post(f"{base}/v1/suggest/next", json={
                    "user_id": uid, "source_type": src, "top_k": 5,
                    "exclude_types": excl, "task": "branch" if n_excl else "next"})
                kind = f"next_excl{n_excl}"
            elif roll < 0.88 and pairs:
                pair = rng.choice(pairs)
                r = await client.post(f"{base}/v1/suggest/insertion", json={
                    "user_id": uid, "upstream_type": pair[0], "downstream_type": pair[1], "top_k": 3})
                kind = "insertion"
            elif roll < 0.95:
                r = await client.post(f"{base}/v1/feedback", json={
                    "user_id": uid, "kind": rng.choice(["accept", "reject", "ignore"]),
                    "source_type": src, "candidate_type": rng.choice(sources)})
                kind = "feedback"
            else:
                r = await client.post(f"{base}/v1/transition", json={
                    "user_id": uid, "source_type": src, "target_type": rng.choice(sources)})
                kind = "transition"
            if r.status_code != 200:
                err = True
        except Exception:
            err = True
        ms = (time.perf_counter() - t0) * 1000.0
        results.append((kind, ms, err))
        # human pacing with jitter
        await asyncio.sleep(max(0.5, rng.gauss(pacing, pacing * 0.3)))


async def run(args):
    traffic = json.load(open("trash/stress_traffic.json"))
    sources, weights = traffic["sources"], traffic["weights"]
    pairs = [tuple(p) for p in traffic["pairs"]]
    results = []
    limits = httpx.Limits(max_connections=args.users + 100, max_keepalive_connections=min(args.users, 500))
    timeout = httpx.Timeout(20.0)
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        tasks = []
        # this process simulates users [worker_id::procs] slice
        per_proc = args.users // args.procs
        start = args.worker_id * per_proc
        end = start + per_proc
        for i in range(start, end):
            tasks.append(asyncio.create_task(
                user_loop(f"scale_u{i}", args.port, sources, weights, pairs, args.pacing, args.duration, results, client)))
        await asyncio.gather(*tasks, return_exceptions=True)

    by_kind = {}
    for kind, ms, err in results:
        by_kind.setdefault(kind, []).append(ms)
        by_kind.setdefault("_errors" if err else "_ok", []).append(ms)
    total = len(results)
    errors = len(by_kind.get("_errors", []))
    wall = args.duration
    print(f"RESULT users={args.users} pacing={args.pacing}s worker={args.worker_id}: "
          f"req={total} rps={total/wall:.1f} errors={errors} ({100*errors/max(total,1):.1f}%)")
    for kind in sorted(k for k in by_kind if not k.startswith("_")):
        v = by_kind[kind]
        print(f"  {kind:16s} n={len(v):5d} p50={percentile(v,0.5):7.1f}ms p95={percentile(v,0.95):8.1f}ms p99={percentile(v,0.99):8.1f}ms max={max(v):9.1f}ms")
    print("RAWJSON:" + json.dumps({
        "users": args.users, "pacing": args.pacing, "requests": total, "errors": errors,
        "rps": total / wall,
        "kinds": {k: {"n": len(v), "p50": percentile(v, 0.5), "p95": percentile(v, 0.95), "p99": percentile(v, 0.99)}
                  for k, v in by_kind.items() if not k.startswith("_")}}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8312)
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--pacing", type=float, default=10.0)
    ap.add_argument("--duration", type=float, default=45.0)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--procs", type=int, default=1)
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

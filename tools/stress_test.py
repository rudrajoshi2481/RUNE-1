"""Load/stress harness for the recommendation server.

Spawns N concurrent client processes (true parallelism — no GIL sharing),
each simulating a distinct user hammering the server with a realistic
traffic mix: 90% suggest/next, 4% suggest/insertion, 3% feedback, 3% transitions.

Usage: .venv/bin/python trash/stress_test.py --port 8311 --duration 8
"""

import argparse
import json
import multiprocessing as mp
import random
import time
import urllib.request
import urllib.error


def post(port, path, payload, timeout=10):
    req = urllib.request.Request(
        f"http://localhost:{port}{path}", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        body = urllib.request.urlopen(req, timeout=timeout).read()
        return (time.perf_counter() - t0) * 1000.0, None
    except Exception as exc:
        return (time.perf_counter() - t0) * 1000.0, str(exc)


def client_worker(args):
    """One simulated user: sequential requests, no think time (worst case)."""
    port, user_id, sources, weights, pairs, duration, seed, queue = args
    rng = random.Random(seed)
    lat = {"suggest": [], "insertion": [], "feedback": [], "transition": []}
    errors = 0
    deadline = time.time() + duration
    while time.time() < deadline:
        roll = rng.random()
        src = rng.choices(sources, weights=weights)[0] if weights else rng.choice(sources)
        if roll < 0.90:
            ms, err = post(port, "/v1/suggest/next", {"user_id": user_id, "source_type": src, "top_k": 5})
            lat["suggest"].append(ms)
        elif roll < 0.94 and pairs:
            pair = rng.choice(pairs)
            ms, err = post(port, "/v1/suggest/insertion", {"user_id": user_id, "upstream_type": pair[0], "downstream_type": pair[1], "top_k": 3})
            lat["insertion"].append(ms)
        elif roll < 0.97:
            ms, err = post(port, "/v1/feedback", {"user_id": user_id, "kind": rng.choice(["accept", "reject", "ignore"]), "source_type": src, "candidate_type": rng.choice(sources)})
            lat["feedback"].append(ms)
        else:
            ms, err = post(port, "/v1/transition", {"user_id": user_id, "source_type": src, "target_type": rng.choice(sources)})
            lat["transition"].append(ms)
        if err:
            errors += 1
    queue.put({k: v for k, v in lat.items()} | {"errors": errors, "user": user_id})


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return sorted_vals[idx]


def run_level(port, concurrency, sources, weights, pairs, duration):
    queue = mp.Queue()
    args_list = [
        (port, f"stress_u{i}", sources, weights, pairs, duration, 1000 + i, queue)
        for i in range(concurrency)
    ]
    t0 = time.time()
    procs = [mp.Process(target=client_worker, args=(a,)) for a in args_list]
    for p in procs:
        p.start()
    results = [queue.get() for _ in procs]
    for p in procs:
        p.join()
    wall = time.time() - t0

    all_suggest = sorted(ms for r in results for ms in r["suggest"])
    all_other = sorted(ms for k in ("insertion", "feedback", "transition") for r in results for ms in r[k])
    total_req = len(all_suggest) + len(all_other)
    errors = sum(r["errors"] for r in results)
    return {
        "concurrency": concurrency,
        "wall_s": round(wall, 1),
        "requests": total_req,
        "throughput_rps": round(total_req / wall, 1),
        "errors": errors,
        "suggest_p50": round(percentile(all_suggest, 0.50), 1),
        "suggest_p95": round(percentile(all_suggest, 0.95), 1),
        "suggest_p99": round(percentile(all_suggest, 0.99), 1),
        "suggest_max": round(max(all_suggest, default=0), 1),
        "write_p95": round(percentile(all_other, 0.95), 1),
        "per_user_rps": round((total_req / wall) / concurrency, 2),
    }


def load_corpus_traffic():
    try:
        data = json.load(open("trash/stress_traffic.json"))
        return data["sources"], data["weights"], [tuple(p) for p in data["pairs"]]
    except Exception:
        return None, None, None


def get_sources_and_pairs(port):
    """Pull realistic source types: use real hub node types that have transitions."""
    # probe: sys:data:input-file had transitions in the smoke test; gather a
    # realistic spread by asking for suggestions for a handful of probe types
    import sqlite3, os
    probes = ["sys:data:input-file"]
    # harvest types from suggestions themselves — they're real catalog nodes
    seen = set(probes)
    for probe in list(probes):
        ms, _ = None, None
        try:
            body = json.loads(urllib.request.urlopen(
                urllib.request.Request(f"http://localhost:{port}/v1/suggest/next",
                                       data=json.dumps({"user_id": "probe", "source_type": probe, "top_k": 20}).encode(),
                                       headers={"Content-Type": "application/json"}), timeout=10).read())
            for row in body.get("suggestions", []):
                seen.add(row["type"])
        except Exception:
            pass
    sources = sorted(seen)
    pairs = []
    if len(sources) >= 2:
        pairs = [(sources[i], sources[i + 1]) for i in range(0, len(sources) - 1, 2)]
    return sources, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8311)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--levels", default="1,4,8,16,32,64")
    args = ap.parse_args()

    sources, weights, pairs = load_corpus_traffic()
    if not sources:
        print("missing trash/stress_traffic.json", flush=True)
        return
    print(f"traffic shape: {len(sources)} weighted source types, {len(pairs)} insertion pairs", flush=True)

    rows = []
    for level in [int(x) for x in args.levels.split(",")]:
        row = run_level(args.port, level, sources, weights, pairs, args.duration)
        rows.append(row)
        print(f"c={row['concurrency']:3d}  rps={row['throughput_rps']:7.1f}  "
              f"suggest p50={row['suggest_p50']:5.1f}ms p95={row['suggest_p95']:6.1f}ms "
              f"p99={row['suggest_p99']:6.1f}ms max={row['suggest_max']:7.1f}ms  "
              f"write_p95={row['write_p95']:5.1f}ms  errors={row['errors']}", flush=True)
    print("\nJSON:" + json.dumps(rows))


if __name__ == "__main__":
    main()

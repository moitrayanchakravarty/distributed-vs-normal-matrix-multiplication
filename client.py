"""
client.py - Node 1 (coordinator) and benchmark driver.

Author : Moitrayan Chakravarty (Roll No. 230710007034)
Subject: Distributed Systems - Distributed vs. Normal Matrix Multiplication

For each matrix size N the program:
  1. Generates two random N x N matrices A and B (fixed seed).
  2. Normal run      : multiplies A x B entirely on this node.
  3. Distributed run : retains the upper half of the rows of A, sends the lower
                       half and the whole of B to Node 2, computes its own half
                       concurrently with Node 2, and merges the two halves.
  4. Repeats both runs several times (alternating) and averages the times.
  5. Verifies that the distributed result equals the normal result.
  6. Prints a results table and writes it to a CSV file.

Usage:
    python client.py                                   # default sizes
    python client.py --sizes 20 100 500                # selected sizes
    python client.py --server http://192.168.1.7:8000  # Node 2 on another computer
"""

import argparse
import csv
import random
import sys
import threading
import time
from xmlrpc.client import ServerProxy

from common import multiply, random_matrix


# --------------------------------------------------------------------------
# The two approaches being compared
# --------------------------------------------------------------------------

def run_normal(A, B):
    """Single-node approach. Returns (result, time in ms)."""
    start = time.perf_counter()
    C = multiply(A, B)
    return C, (time.perf_counter() - start) * 1000


def run_distributed(A, B, server_url):
    """Two-node approach using a row-wise split of A.

    Row i of the product depends only on row i of A and on all of B, so the
    two halves are independent and can be computed concurrently.

    Returns (result, info), where info contains the timing breakdown in ms.
    """
    n = len(A)
    mid = n // 2                      # rows [0, mid) stay here; rows [mid, n) go to Node 2
    shared = {}                       # used by the helper thread to return its outcome

    def ask_server():
        # Executed in a helper thread so that the main thread can compute the
        # local half while the remote call is in progress. Node 2 runs in a
        # separate process, so its half executes in parallel.
        try:
            proxy = ServerProxy(server_url)                     # one proxy per thread
            shared["reply"] = proxy.multiply_rows(A[mid:], B)   # remote procedure call
        except Exception as error:
            shared["error"] = error                             # re-raised by the main thread

    # The timer covers the complete distributed operation:
    # sending, computation, receiving and merging.
    start = time.perf_counter()

    helper = threading.Thread(target=ask_server)
    helper.start()                    # 1. send the lower half of A and B to Node 2

    local_start = time.perf_counter()
    top_rows = multiply(A[:mid], B)   # 2. compute the upper half locally
    local_ms = (time.perf_counter() - local_start) * 1000

    helper.join()                     # 3. wait for the result from Node 2
    if "error" in shared:
        raise RuntimeError(f"Remote call to {server_url} failed: {shared['error']}")

    reply = shared["reply"]
    C = top_rows + reply["rows"]      # 4. merge: upper rows followed by lower rows
    total_ms = (time.perf_counter() - start) * 1000

    # The two halves run in parallel, so the ideal time equals that of the
    # slower half. Overhead is the remainder: serialization, transmission,
    # waiting and merging.
    ideal_ms = max(local_ms, reply["compute_ms"])
    info = {
        "total_ms": total_ms,
        "local_ms": local_ms,
        "remote_ms": reply["compute_ms"],
        "overhead_ms": total_ms - ideal_ms,
    }
    return C, info


# --------------------------------------------------------------------------
# Benchmark helpers
# --------------------------------------------------------------------------

def default_runs(n):
    """Number of repetitions per size: more for short runs, fewer for long runs."""
    if n <= 100:
        return 20
    if n <= 300:
        return 5
    if n <= 500:
        return 3
    return 1


def mean(values):
    return sum(values) / len(values)


def benchmark_size(n, server_url, runs, seed):
    """Time both approaches for one matrix size and return one result row."""
    # The seed is offset by n so that each size has its own repeatable matrices.
    rng = random.Random(seed + n)
    A = random_matrix(n, rng)
    B = random_matrix(n, rng)

    normal_times, dist_infos = [], []
    for _ in range(runs):
        # The approaches alternate so that gradual changes in system conditions
        # (e.g. CPU temperature, background activity) affect both equally.
        C_normal, t_normal = run_normal(A, B)
        C_dist, info = run_distributed(A, B, server_url)
        normal_times.append(t_normal)
        dist_infos.append(info)

    # Correctness is checked on the results of the last repetition,
    # which avoids an additional run.
    correct = (C_normal == C_dist)

    normal_ms = mean(normal_times)
    dist_ms = mean([i["total_ms"] for i in dist_infos])
    return {
        "N": n,
        "runs": runs,
        "normal_ms": round(normal_ms, 2),
        "distributed_ms": round(dist_ms, 2),
        "speedup": round(normal_ms / dist_ms, 3),   # above 1 means distributed is faster
        "local_half_ms": round(mean([i["local_ms"] for i in dist_infos]), 2),
        "remote_half_ms": round(mean([i["remote_ms"] for i in dist_infos]), 2),
        "overhead_ms": round(mean([i["overhead_ms"] for i in dist_infos]), 2),
        "correct": correct,
    }


def print_table(rows):
    print()
    print(f"{'N':>6} {'Normal(ms)':>12} {'Distrib(ms)':>12} {'Speedup':>9} "
          f"{'Overhead(ms)':>13} {'Correct':>8}")
    print("-" * 66)
    for r in rows:
        print(f"{r['N']:>6} {r['normal_ms']:>12.2f} {r['distributed_ms']:>12.2f} "
              f"{r['speedup']:>8.2f}x {r['overhead_ms']:>13.2f} "
              f"{'yes' if r['correct'] else 'NO':>8}")
    print()
    print("Speedup > 1.00x : the distributed approach was faster.")
    print("Speedup < 1.00x : communication overhead exceeded the time saved.")


def save_csv(rows, path):
    # newline="" prevents blank lines between rows on Windows.
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# Main program
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Node 1: distributed vs. normal matrix multiplication")
    # The numeric address is used instead of "localhost": on Windows, "localhost"
    # may resolve to the IPv6 address ::1 first, which the server does not listen
    # on, adding a delay of about 2 seconds to every connection.
    parser.add_argument("--server", default="http://127.0.0.1:8000",
                        help="Address of Node 2 (default http://127.0.0.1:8000)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 100, 200, 300, 500],
                        help="Matrix sizes N to test (default: 20 100 200 300 500)")
    parser.add_argument("--runs", type=int, default=None,
                        help="Repetitions per size (default: chosen automatically by size)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible matrices (default 42)")
    parser.add_argument("--output", default="results.csv",
                        help="CSV output file (default results.csv)")
    args = parser.parse_args()

    if any(n < 2 for n in args.sizes):
        sys.exit("Every size must be at least 2 (each node needs at least one row).")

    # Verify that Node 2 is reachable before starting the benchmark.
    try:
        ServerProxy(args.server).ping()
    except Exception as error:
        sys.exit(f"Cannot reach the server at {args.server}\n"
                 f"  ({error})\n"
                 f"Start the server first with: python server.py")
    print(f"Connected to Node 2 at {args.server}")

    rows = []
    for n in args.sizes:
        runs = args.runs if args.runs else default_runs(n)
        print(f"[N={n}] running {runs} round(s)...", flush=True)
        rows.append(benchmark_size(n, args.server, runs, args.seed))

    print_table(rows)
    save_csv(rows, args.output)
    print(f"Results saved to {args.output}")

    if not all(r["correct"] for r in rows):
        sys.exit("ERROR: the distributed result differed from the normal result.")


if __name__ == "__main__":
    main()

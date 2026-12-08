"""
server.py - Node 2 (worker).

Author : Moitrayan Chakravarty (Roll No. 230710007034)
Subject: Distributed Systems - Distributed vs. Normal Matrix Multiplication

Receives a set of rows of A and the complete matrix B from the client,
multiplies them, and returns the resulting rows together with the
computation time. Communication uses XML-RPC (Python standard library).

Usage:
    python server.py                    # accepts connections from this computer only
    python server.py --host 0.0.0.0     # accepts connections from other computers

The server must be started before client.py.
"""

import argparse
import time
from xmlrpc.server import SimpleXMLRPCServer

from common import multiply


def multiply_rows(A_rows, B):
    """Remote procedure invoked by the client.

    A_rows : the rows of A assigned to this node
    B      : the complete second matrix (each output element needs a full
             column of B)

    Returns a dictionary with the computed rows and the time spent computing
    on this node. The client uses the computation time to determine the
    communication overhead.
    """
    print(f"  Request received: {len(A_rows)} rows of A, B is {len(B)}x{len(B)}.")

    start = time.perf_counter()
    rows = multiply(A_rows, B)
    compute_ms = (time.perf_counter() - start) * 1000

    print(f"  Computation completed in {compute_ms:.1f} ms. Result returned.")
    return {"rows": rows, "compute_ms": compute_ms}


def ping():
    """Lightweight procedure used by the client to verify connectivity."""
    return "pong"


def main():
    parser = argparse.ArgumentParser(description="Node 2: matrix multiplication worker")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Interface to bind to. 127.0.0.1 accepts this computer only "
                             "(default); 0.0.0.0 accepts other computers.")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to listen on (default 8000)")
    args = parser.parse_args()

    # Per-request logging is disabled; the progress messages above are used instead.
    server = SimpleXMLRPCServer((args.host, args.port), logRequests=False)
    server.register_function(multiply_rows)
    server.register_function(ping)

    print(f"Node 2 ready on {args.host}:{args.port} (press Ctrl+C to stop)")
    try:
        server.serve_forever()                # requests are handled one at a time
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()

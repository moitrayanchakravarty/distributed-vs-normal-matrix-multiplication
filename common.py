"""
common.py - Code shared by both nodes.

Author : Moitrayan Chakravarty (Roll No. 230710007034)
Subject: Distributed Systems - Distributed vs. Normal Matrix Multiplication

The single-node run, the local half on Node 1 and the remote half on Node 2
all use the functions defined here. A single shared implementation ensures
that the time comparison measures only the effect of distribution.
"""

import random


def random_matrix(n, rng):
    """Return an n x n matrix (a list of n rows) of random integers 0-9.

    `rng` is a random.Random instance created with a fixed seed by the client,
    so that the same seed always produces the same matrices (reproducibility).
    Small values keep every result far below the XML-RPC integer limit
    (2^31 - 1); the largest possible entry of the product is 81 * n.
    """
    return [[rng.randint(0, 9) for _ in range(n)] for _ in range(n)]


def multiply(A, B):
    """Return the matrix product A x B using the classical O(N^3) algorithm.

    A may contain any number of rows (this permits a node to process only a
    subset of the rows of A); B must be the complete matrix.

    Definition: C[i][j] = sum over k of A[i][k] * B[k][j]
    """
    if not A:                       # no rows: nothing to compute
        return []
    if len(A[0]) != len(B):         # columns of A must equal rows of B
        raise ValueError("Matrix dimensions are incompatible for multiplication")

    # Transpose B once so that each column can be traversed like a row.
    B_columns = list(zip(*B))

    # Pure Python is used intentionally (no NumPy): an optimized library
    # would reduce the computation time far below the communication time.
    return [
        [sum(a * b for a, b in zip(row, col)) for col in B_columns]
        for row in A
    ]

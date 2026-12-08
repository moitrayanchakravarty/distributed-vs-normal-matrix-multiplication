# Distributed vs. Normal Matrix Multiplication


**Task:** Performance comparison of matrix multiplication on a two-node distributed system and on a single node

| | |
|---|---|
| **Name** | Moitrayan Chakravarty |
| **Course** | B.Tech in Computer Science and Engineering, Jorhat Engineering College, Assam |
| **Semester** | 7th |
| **Roll Number** | 230710007034 |

---

## 1. Objective

To multiply two N x N matrices by dividing the work between two nodes that communicate over a network, to merge the partial results into the final matrix, and to compare the execution time of this distributed approach with the conventional approach in which the entire multiplication is performed on a single node. The base case is N = 20; larger sizes are included to study how the comparison changes with problem size.

## 2. Approach

### 2.1 Row-wise partitioning

In the product C = A x B, row *i* of C depends only on row *i* of A and on all of B. The rows of C are therefore independent of one another and can be computed by different nodes without any coordination during the computation.

The rows of A are divided into two halves:

| Node | Role | Rows of A handled | Data held or received |
|---|---|---|---|
| Node 1 | Coordinator (client) | 0 to N/2 - 1 | A, B |
| Node 2 | Worker (server) | N/2 to N - 1 | Rows N/2 to N - 1 of A, and all of B |

### 2.2 Architecture

```
                 +----------------------+
                 |  NODE 1 (client.py)  |
                 |  holds A and B       |
                 +----------+-----------+
          rows 0..N/2-1     |      rows N/2..N-1  (+ all of B)
          computed locally  |      sent over the network (XML-RPC)
                            v
                 +----------------------+
                 |  NODE 2 (server.py)  |
                 |  computes its rows   |
                 +----------+-----------+
                            |  result rows returned
                            v
     NODE 1 merges: C = [rows from Node 1] + [rows from Node 2]
```

### 2.3 Sequence of a distributed run

1. Node 1 generates matrices A and B.
2. Node 1 sends the lower half of the rows of A, together with B, to Node 2 through a remote procedure call.
3. Node 1 computes the upper half of the rows of C while Node 2 computes the lower half concurrently.
4. Node 2 returns its computed rows and the time it spent computing.
5. Node 1 concatenates the two halves to form C.

### 2.4 Normal (baseline) run

The complete product A x B is computed on a single node using the same `multiply()` function as in the distributed run. Using identical code in both approaches ensures that the comparison measures only the effect of distribution.

## 3. Implementation

| Aspect | Description |
|---|---|
| Language | Python 3 (standard library only) |
| Communication | XML-RPC over HTTP (`xmlrpc.server`, `xmlrpc.client`) |
| Concurrency on Node 1 | A helper thread performs the remote call while the main thread computes the local half |
| Concurrency on Node 2 | Separate process; its computation runs in parallel with Node 1 |
| Multiplication | Classical algorithm, O(N^3), implemented in pure Python (no NumPy) |
| Input data | Random integers in the range 0 to 9, generated from a fixed seed |
| Timing | `time.perf_counter()`; the distributed measurement includes sending, computation, receiving and merging |
| Averaging | Each size is repeated several times; normal and distributed runs alternate; the mean is reported |
| Verification | The distributed result is compared element by element with the normal result for every size |

### 3.1 Overhead metric

The two halves execute in parallel, so the ideal distributed time equals the time of the slower half. The overhead is defined as

```
Overhead = T_distributed - max(T_local_half, T_remote_half)
```

and represents the time spent on data serialization, transmission, waiting and merging.

### 3.2 Project structure

| File | Purpose |
|---|---|
| `common.py` | `multiply()` and `random_matrix()`, shared by both nodes |
| `server.py` | Node 2: receives rows of A and the matrix B, returns the computed rows |
| `client.py` | Node 1: executes both approaches, prints the results table, writes `results.csv` |
| `plot_results.py` | Generates `results.png` from `results.csv` (requires matplotlib) |
| `requirements.txt` | Lists matplotlib, which is needed only for plotting |

## 4. Requirements

- Python 3.8 or later (developed on Python 3.12)
- No third-party packages for the benchmark itself
- `matplotlib` for `plot_results.py` only: `pip install matplotlib`

## 5. Execution Procedure

### 5.1 Single computer (two processes)

**Terminal 1: Node 2 (server)**
```
python server.py
```
Output: `Node 2 ready on 127.0.0.1:8000`

**Terminal 2: Node 1 (client)**
```
python client.py
```

Default matrix sizes are N = 20, 100, 200, 300 and 500. Other sizes can be specified:
```
python client.py --sizes 20 100 200 300 500 1000
```

The graph is generated with:
```
python plot_results.py
```

The server is stopped with Ctrl+C.

### 5.2 Two physical computers

1. Both computers are connected to the same local network, and the project folder is present on both.
2. The IPv4 address of the server computer is obtained with `ipconfig` (for example, `192.168.1.7`).
3. On the server computer: `python server.py --host 0.0.0.0`
4. Inbound access for Python is permitted in the firewall (private network).
5. On the client computer: `python client.py --server http://192.168.1.7:8000`

No change to the source code is required.

### 5.3 Command-line options of `client.py`

| Option | Meaning | Default |
|---|---|---|
| `--sizes N1 N2 ...` | Matrix sizes to test | `20 100 200 300 500` |
| `--runs K` | Repetitions per size | Automatic: 20 (N <= 100), 5 (N <= 300), 3 (N <= 500), 1 (N > 500) |
| `--server URL` | Address of Node 2 | `http://127.0.0.1:8000` |
| `--seed S` | Random seed | `42` |
| `--output FILE` | CSV output file | `results.csv` |

Options of `server.py`: `--host` (default `127.0.0.1`) and `--port` (default `8000`).

### 5.4 Output columns

| Column | Meaning |
|---|---|
| N | Matrix dimension (N x N) |
| Normal (ms) | Mean time of the single-node multiplication |
| Distrib (ms) | Mean time of the complete distributed run |
| Speedup | Normal / Distributed; a value above 1.00 indicates the distributed approach was faster |
| Overhead (ms) | As defined in Section 3.1 |
| Correct | Whether the distributed result equals the normal result |

`results.csv` additionally contains `runs`, `local_half_ms` and `remote_half_ms`.

## 6. Experimental Setup

| Item | Details |
|---|---|
| Processor | AMD Ryzen 7 7840HS (8 cores, 16 logical processors) |
| Memory | 15.6 GB |
| Operating system | Windows 11 Home Single Language |
| Python version | 3.12.10 |
| Configuration | Two processes on one computer (Node 1 and Node 2 in separate PowerShell windows, communicating over the loopback interface) |
| Power mode | Best performance, computer connected to mains power |
| Random seed | 42 |

## 7. Results

### 7.1 Execution times

Times are means over the stated number of repetitions. The measurement for N = 1000 is a single run.

| N | Runs | Normal (ms) | Distributed (ms) | Speedup | Overhead (ms) | Correct |
|---|---|---|---|---|---|---|
| 20 | 20 | 0.41 | 2.66 | 0.15 | 2.41 | Yes |
| 100 | 20 | 38.90 | 69.49 | 0.56 | 48.93 | Yes |
| 200 | 5 | 294.26 | 387.09 | 0.76 | 188.03 | Yes |
| 300 | 5 | 998.51 | 1149.73 | 0.87 | 396.19 | Yes |
| 500 | 3 | 4973.26 | 4760.07 | 1.04 | 1113.18 | Yes |
| 1000 | 1 | 35002.52 | 32193.34 | 1.09 | 4102.48 | Yes |

### 7.2 Computation time of each half

| N | Normal / 2 (ms) | Node 1 half (ms) | Node 2 half (ms) | Node 2 half relative to Normal / 2 |
|---|---|---|---|---|
| 20 | 0.21 | 0.23 | 0.21 | +2% |
| 100 | 19.45 | 19.37 | 20.56 | +6% |
| 200 | 147.13 | 149.28 | 197.92 | +35% |
| 300 | 499.26 | 505.29 | 753.54 | +51% |
| 500 | 2486.63 | 2707.02 | 3646.89 | +47% |
| 1000 | 17501.26 | 18242.97 | 28090.86 | +61% |

The Node 1 and Node 2 times are the computation times of the two halves, taken from `results.csv` (`local_half_ms` and `remote_half_ms`).

### 7.3 Graph

![Execution time and speedup against matrix size](results.png)

*Figure 1: Execution time (left) and speedup (right) against matrix size N, on logarithmic axes.*

### 7.4 Execution screenshots

![Node 2 (server) terminal](screenshots/server_terminal.png)

*Figure 2: Node 2 (server) receiving requests and returning results.*

![Node 1 (client) terminal](screenshots/client_terminal.png)

*Figure 3: Node 1 (client) executing the benchmark and printing the results table.*



## 8. Conclusion

The distributed approach is beneficial only when the computation outweighs the communication cost. For N = 20 it was about 6.5 times slower than the single-node approach (2.66 ms against 0.41 ms), and the break-even point was reached at N = 500. The best speedup measured was 1.09 at N = 1000, below the theoretical maximum of 2 for two nodes.

The results confirm that the computation grows as O(N^3) while the communication grows as O(N^2), so the benefit of distribution increases with problem size. At N = 1000, communication overhead accounted for 13% of the distributed time, and the longer computation time of the Node 2 half accounted for most of the remaining gap to the ideal. For small problems, such as the 20 x 20 case, a single node is more efficient.

## 11. Reproducibility

- Input matrices are generated from a fixed seed (`--seed`, default 42); a size N always yields the same matrices.
- Each size is repeated and averaged, and the normal and distributed runs alternate within each repetition so that gradual changes in system conditions affect both equally.
- Measurements are most stable with the computer connected to mains power, the power mode set to Best performance, and other applications closed.
- Steps to reproduce: install Python (Section 4), start `server.py`, run `client.py` with the sizes of Section 7.1, and compare the generated `results.csv`.

## 12. Troubleshooting

| Problem | Resolution |
|---|---|
| `Python was not found` | Install Python and open a new terminal window |
| `Cannot reach the server` | Start `server.py` first; verify that the address and port match |
| `Address already in use` | Stop the earlier server process, or use `--port 8001` on both programs |
| Connection fails across computers | Start the server with `--host 0.0.0.0`, allow it through the firewall, and use the server's actual IP address |
| N = 1000 takes several minutes | Expected for pure Python arithmetic |
| `matplotlib is not installed` | `pip install matplotlib` (required only for plotting) |
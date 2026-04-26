import numpy as np
import time
import matplotlib.pyplot as plt
import argparse

import urllib.request
import gzip
import os

SEED = 42
rng = np.random.default_rng(SEED)

WORD_BITS = 64

try:
    import cupy as cp
except Exception:
    cp = None

def download_snap_graph(url, filename):
    """Download a SNAP edge list file."""
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename + ".gz")
        with gzip.open(filename + ".gz", 'rb') as f_in:
            with open(filename, 'wb') as f_out:
                f_out.write(f_in.read())
        os.remove(filename + ".gz")
        print("Done.")
    else:
        print(f"{filename} already exists, skipping download.")

def _popcount_uint64(x):
    x = np.asarray(x, dtype=np.uint64)
    if hasattr(np, "bit_count"):
        return np.bit_count(x)
    y = x.copy()
    y = y - ((y >> np.uint64(1)) & np.uint64(0x5555555555555555))
    y = (y & np.uint64(0x3333333333333333)) + ((y >> np.uint64(2)) & np.uint64(0x3333333333333333))
    y = (y + (y >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    y = (y * np.uint64(0x0101010101010101)) >> np.uint64(56)
    return y.astype(np.uint8)


def pack_rows_gf2(M):
    M = (M & 1).astype(np.uint8)
    n_rows, n_cols = M.shape
    words = (n_cols + WORD_BITS - 1) // WORD_BITS
    packed = np.zeros((n_rows, words), dtype=np.uint64)

    for bit in range(WORD_BITS):
        cols = np.arange(bit, n_cols, WORD_BITS)
        if cols.size == 0:
            continue
        packed[:, :cols.size] |= (M[:, cols].astype(np.uint64) << np.uint64(bit))
    return packed


def unpack_rows_gf2(packed, n_cols):
    n_rows, words = packed.shape
    out = np.zeros((n_rows, n_cols), dtype=np.int32)
    for w in range(words):
        base = w * WORD_BITS
        width = min(WORD_BITS, n_cols - base)
        if width <= 0:
            break
        word = packed[:, w]
        for b in range(width):
            out[:, base + b] = ((word >> np.uint64(b)) & np.uint64(1)).astype(np.int32)
    return out

def make_matrix(n, density):
    A = (rng.random((n, n)) < density).astype(np.int32)
    return A

def exact_bmm(A, B):
    return (A @ B > 0).astype(np.int32) #@ means matrix multiplication, >0 converts to boolean, astype converts to int (0/1)


def exact_bmm_cuda(A, B):
    if cp is None:
        raise RuntimeError("CuPy is not available. Install cupy-cuda12x (or matching CUDA build).")
    A_gpu = cp.asarray(A, dtype=cp.int8)
    B_gpu = cp.asarray(B, dtype=cp.int8)
    C_gpu = (A_gpu @ B_gpu) > 0
    return cp.asnumpy(C_gpu.astype(cp.int32))


def benchmark_exact_bmm_cuda(A, B):
    if cp is None:
        return None, None
    start = cp.cuda.Event()
    end = cp.cuda.Event()
    A_gpu = cp.asarray(A, dtype=cp.int8)
    B_gpu = cp.asarray(B, dtype=cp.int8)
    start.record()
    C_gpu = (A_gpu @ B_gpu) > 0
    end.record()
    end.synchronize()
    elapsed = cp.cuda.get_elapsed_time(start, end) / 1000.0
    return cp.asnumpy(C_gpu.astype(cp.int32)), elapsed


def exact_gf2_bmm(A, B):
    return ((A.astype(np.int64) @ B.astype(np.int64)) & 1).astype(np.int32)


def gf2_bitslice_bmm(A, B):
    n = A.shape[0]
    A_packed = pack_rows_gf2(A)
    BT_packed = pack_rows_gf2(B.T)

    C = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        anded = np.bitwise_and(A_packed[i][None, :], BT_packed)
        parity = (_popcount_uint64(anded).sum(axis=1) & 1).astype(np.int32)
        C[i, :] = parity
    return C


def gf2_m4rm_bmm(A, B, t=4):
    n = A.shape[0]
    A_bin = (A & 1).astype(np.int32)
    B_packed = pack_rows_gf2(B)
    words = B_packed.shape[1]

    C_packed = np.zeros((n, words), dtype=np.uint64)

    for k in range(0, n, t):
        t_eff = min(t, n - k)
        rows = B_packed[k:k + t_eff, :]

        table_size = 1 << t_eff
        table = np.zeros((table_size, words), dtype=np.uint64)

        for mask in range(1, table_size):
            lsb = mask & -mask
            bit = lsb.bit_length() - 1
            table[mask] = np.bitwise_xor(table[mask ^ lsb], rows[bit])

        weights = (1 << np.arange(t_eff, dtype=np.int32))
        idx = (A_bin[:, k:k + t_eff] * weights).sum(axis=1)
        C_packed ^= table[idx]

    return unpack_rows_gf2(C_packed, n)

def failure_rate(estimated, exact):
    ones = np.sum(exact == 1)
    if ones == 0:
        return 0.0
    missed = np.sum((estimated == 0) & (exact == 1))
    return missed / ones


def accuracy_rate(estimated, exact):
    return 1.0 - failure_rate(estimated, exact)

def naive_bmm(A, B):

    n = len(A)
    C = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if A[i, k] == 1 and B[k, j] == 1:
                    C[i, j] = 1
                    break
    return C

def strassen_bmm(A, B):
    C_int = A.astype(np.int64) @ B.astype(np.int64)
    return (C_int > 0).astype(np.int32)

def pseudo_2x2(A, B):
    h = len(A) // 2
    A11, A12 = A[:h, :h], A[:h, h:]
    A21, A22 = A[h:, :h], A[h:, h:]
    B11, B12 = B[:h, :h], B[:h, h:]
    B21, B22 = B[h:, :h], B[h:, h:]

    C = np.zeros_like(A)
    C[:h, :h] = A12 @ B21 #missing A11 @ B11 would be the correct term, but we intentionally omit it to create a "pseudo" version that can fail, which is useful for testing the probabilistic algorithms.
    C[:h, h:] = A11 @ B12 + A12 @ B22
    C[h:, :h] = A21 @ B11 + A22 @ B21
    C[h:, h:] = A21 @ B12 + A22 @ B22
    return C

def pseudo_recursive (A, B, depth):

    if depth == 0:
        return (A @ B) % 2
    
    h = len(A) // 2
    A11, A12 = A[:h, :h], A[:h, h:]
    A21, A22 = A[h:, :h], A[h:, h:]     
    B11, B12 = B[:h, :h], B[:h, h:]
    B21, B22 = B[h:, :h], B[h:, h:]

    C = np.zeros_like(A)
    C[:h, :h] = pseudo_recursive(A12, B21, depth - 1)
    C[:h, h:] = (pseudo_recursive(A11, B12, depth - 1) + pseudo_recursive(A12, B22, depth - 1)) % 2
    C[h:, :h] = (pseudo_recursive(A21, B11, depth - 1) + pseudo_recursive(A22, B21, depth - 1)) % 2
    C[h:, h:] = (pseudo_recursive(A21, B12, depth - 1) + pseudo_recursive(A22, B22, depth - 1)) % 2
    return C

def kk(A, B, depth, iterations = 5):
    n = len(A)
    result = np.zeros((n, n), dtype=np.int32)

    for _ in range(iterations):
        mask = rng.integers(0, 2, size=(n, n), dtype=np.int32)
        B_masked = B * mask

        C = pseudo_recursive(A, B_masked, depth)
        result = np.clip(result + C, 0, 1)
    return result

def harris(A, B, depth, oversample = None):
    n = len(A)

    if oversample is None:
        oversample = max (2, n // (2 ** depth))
    m = (2 ** depth) * oversample
    
    F1 = rng.integers(0, n, size=m)
    F2 = rng.integers(0, n, size=m)
    F3 = rng.integers(0, n, size=m)

    A_bar = A[np.ix_(F1, F3)].astype(np.int32)
    B_sampled = B[np.ix_(F3, F2)].astype(np.int32)

    mask = rng.integers(0, 2, size=(m, m), dtype=np.int32)
    B_bar = B_sampled * mask

    m2 = 1
    while m2 < m:
        m2 *= 2 
    A_pad = np.zeros((m2, m2), dtype=np.int32)
    B_pad = np.zeros((m2, m2), dtype=np.int32)
    A_pad[:m, :m] = A_bar
    B_pad[:m, :m] = B_bar

    s = int(np.log2(m2))
    C_bar = pseudo_recursive(A_pad, B_pad, s)[:m, :m]

    result = np.zeros((n, n), dtype=np.int32)
    xs, ys = np.where(C_bar == 1)

    for x, y in zip(xs, ys):
        result[F1[x], F2[y]] = 1
    return result


def load_snap_adjacency(filepath, max_nodes=64):
    edges = []
    nodes = set()

    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            edges.append((u, v))
            nodes.add(u)
            nodes.add(v)

    adjacency = {}
    for u, v in edges:
        adjacency.setdefault(u, []).append(v)
        adjacency.setdefault(v, []).append(u)

    # Start BFS from highest-degree node — guaranteed to reach many nodes
    start = max(adjacency.keys(), key=lambda x: len(adjacency[x]))

    visited = []
    queue = [start]
    seen = {start}

    while queue and len(visited) < max_nodes:
        node = queue.pop(0)
        visited.append(node)
        for neighbor in adjacency.get(node, []):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)

    selected = visited[:max_nodes]
    node_to_idx = {node: idx for idx, node in enumerate(selected)}
    n = len(selected)

    A = np.zeros((n, n), dtype=np.int32)
    for u, v in edges:
        if u in node_to_idx and v in node_to_idx:
            A[node_to_idx[u], node_to_idx[v]] = 1

    n2 = 1
    while n2 < n:
        n2 *= 2
    A_pad = np.zeros((n2, n2), dtype=np.int32)
    A_pad[:n, :n] = A

    actual_density = A.sum() / (n * n)
    print(f"Loaded graph: {n} nodes (BFS from highest-degree node), "
          f"density={actual_density:.4f}, padded to {n2}×{n2}")
    return A_pad, n2, n   # also return n_orig so we don't need to compute it separately

def harris_dependent_rounding(A, B, depth, oversample=None):
    """
    Harris algorithm with dependent rounding for hash functions F1, F2, F3.
    
    Instead of purely random hash functions (where some original indices
    get 0 slots and others get 3), we force every original index to get
    exactly floor(m/n) or ceil(m/n) slots — as equal as possible.
    
    This is the improvement suggested in Harris (2023) Section 8.
    Same single-pass structure as harris(), just smarter hash construction.
    """
    n = len(A)

    if oversample is None:
        oversample = max(2, n // (2 ** depth))
    m = (2 ** depth) * oversample

    def make_balanced_hash(n, m):
        """
        Build a hash array of length m mapping to [0..n-1]
        where each value appears exactly floor(m/n) or ceil(m/n) times.
        """
        base  = m // n        # everyone gets at least this many slots
        extra = m % n         # this many indices get one extra slot

        # Build the array: first `extra` indices get (base+1) slots,
        # remaining (n - extra) indices get base slots
        F = []
        for orig_idx in range(n):
            count = base + 1 if orig_idx < extra else base
            F.extend([orig_idx] * count)

        F = np.array(F, dtype=np.int64)
        rng.shuffle(F)        # shuffle so positions are random but coverage balanced
        return F

    # Build balanced hash functions
    F1 = make_balanced_hash(n, m)
    F2 = make_balanced_hash(n, m)
    F3 = make_balanced_hash(n, m)

    # Everything below is identical to harris()
    A_bar     = A[np.ix_(F1, F3)].astype(np.int32)
    B_sampled = B[np.ix_(F3, F2)].astype(np.int32)
    mask      = rng.integers(0, 2, size=(m, m), dtype=np.int32)
    B_bar     = B_sampled * mask

    m2 = 1
    while m2 < m:
        m2 *= 2
    A_pad = np.zeros((m2, m2), dtype=np.int32)
    B_pad = np.zeros((m2, m2), dtype=np.int32)
    A_pad[:m, :m] = A_bar
    B_pad[:m, :m] = B_bar

    s = int(np.log2(m2))
    C_bar = pseudo_recursive(A_pad, B_pad, s)[:m, :m]

    result = np.zeros((n, n), dtype=np.int32)
    xs, ys = np.where(C_bar == 1)
    for x, y in zip(xs, ys):
        result[F1[x], F2[y]] = 1
    return result

def run_step1_experiment(sizes=None, density=0.5, kk_iterations=1):
    """Step 1: Benchmark 4 basic algorithms (naive, strassen, kk, harris)"""
    if sizes is None:
        sizes = [4, 8, 16, 32]

    os.makedirs('results/step_1', exist_ok=True)

    times    = {alg: [] for alg in ['naive', 'strassen', 'kk', 'harris']}
    failures = {'kk': [], 'harris': []}

    print(f"{'n':>4} | {'Naive(s)':>10} | {'Strassen(s)':>12} | "
        f"{'KK(s)':>8} | {'Harris(s)':>10} | "
        f"{'KK fail':>8} | {'Harris fail':>12}")
    print("-" * 90)

    for n in sizes:
        depth = max(2, int(np.log2(n)))

        A = make_matrix(n, density)
        B = make_matrix(n, density)
        C_exact = exact_bmm(A, B)

        # Naive
        t = time.perf_counter()
        naive_bmm(A, B)
        times['naive'].append(time.perf_counter() - t)

        # Strassen
        t = time.perf_counter()
        strassen_bmm(A, B)
        times['strassen'].append(time.perf_counter() - t)

        # KK
        t = time.perf_counter()
        C_kk = kk(A, B, depth, iterations=kk_iterations)
        times['kk'].append(time.perf_counter() - t)
        failures['kk'].append(failure_rate(C_kk, C_exact))

        # Harris
        oversample = max(2, n // (2 ** depth))
        t = time.perf_counter()
        C_h = harris(A, B, depth, oversample=oversample)
        times['harris'].append(time.perf_counter() - t)
        failures['harris'].append(failure_rate(C_h, C_exact))

        print(f"{n:>4} | "
              f"{times['naive'][-1]:>10.5f} | "
              f"{times['strassen'][-1]:>12.5f} | "
              f"{times['kk'][-1]:>8.5f} | "
              f"{times['harris'][-1]:>10.5f} | "
              f"{failures['kk'][-1]:>8.3f} | "
              f"{failures['harris'][-1]:>12.3f}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(sizes, times['naive'],    'o-', color='red',    label='Naive O(n³)')
    ax1.plot(sizes, times['strassen'], 's-', color='blue',   label='Strassen (NumPy)')
    ax1.plot(sizes, times['kk'],       '^-', color='green',  label='KK')
    ax1.plot(sizes, times['harris'],   'D-', color='orange', label='Harris 2023')
    ax1.set_xlabel('Matrix size n')
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Runtime Comparison (Step 1)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(sizes, failures['kk'],     '^-', color='green',  label='KK')
    ax2.plot(sizes, failures['harris'], 'D-', color='orange', label='Harris 2023')
    ax2.axhline(y=0, color='gray', linestyle='--', label='Naive/Strassen (exact)')
    ax2.set_xlabel('Matrix size n')
    ax2.set_ylabel('Failure rate')
    ax2.set_title('Failure Rate Comparison (Step 1)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/step_1/results.png', dpi=150)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("\nPlot saved as results/step_1/results.png")


def run_step1_gf2_experiment(sizes=None, density=0.5):
    """Step 1 GF(2): Benchmark GF(2) optimizations (Bitslice, 4-Russians) vs Step 1 baseline"""
    if sizes is None:
        sizes = [4, 8, 16, 32]

    os.makedirs('results/step_1_gf2', exist_ok=True)

    times = {alg: [] for alg in ['naive', 'strassen', 'bitslice', 'm4rm']}
    
    print(f"\n{'n':>4} | {'Naive(s)':>10} | {'Strassen(s)':>12} | "
        f"{'Bitslice(s)':>12} | {'M4RM(s)':>10}")
    print("-" * 70)

    for n in sizes:
        A = make_matrix(n, density)
        B = make_matrix(n, density)
        C_exact_gf2 = exact_gf2_bmm(A, B)

        # Naive
        t = time.perf_counter()
        naive_bmm(A, B)
        times['naive'].append(time.perf_counter() - t)

        # Strassen
        t = time.perf_counter()
        strassen_bmm(A, B)
        times['strassen'].append(time.perf_counter() - t)

        # GF(2) Bitsliced
        t = time.perf_counter()
        C_bitslice = gf2_bitslice_bmm(A, B)
        times['bitslice'].append(time.perf_counter() - t)

        # Four Russians (M4RM)
        t = time.perf_counter()
        C_m4rm = gf2_m4rm_bmm(A, B, t=4)
        times['m4rm'].append(time.perf_counter() - t)

        # Verify correctness
        assert np.array_equal(C_bitslice, C_exact_gf2), "Bitslice mismatch"
        assert np.array_equal(C_m4rm, C_exact_gf2), "M4RM mismatch"

        print(f"{n:>4} | "
              f"{times['naive'][-1]:>10.5f} | "
              f"{times['strassen'][-1]:>12.5f} | "
              f"{times['bitslice'][-1]:>12.5f} | "
              f"{times['m4rm'][-1]:>10.5f}")

    # Plot: Compare GF(2) methods with Step 1 baseline
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(sizes, times['naive'],    'o-', color='red',    label='Naive O(n³)', linewidth=2)
    ax.plot(sizes, times['strassen'], 's-', color='blue',   label='Strassen (NumPy)', linewidth=2)
    ax.plot(sizes, times['bitslice'], 'x-', color='purple', label='GF(2) Bitslice', linewidth=2)
    ax.plot(sizes, times['m4rm'],     'P-', color='black',  label='GF(2) M4RM', linewidth=2)
    
    ax.set_xlabel('Matrix size n', fontsize=11)
    ax.set_ylabel('Time (seconds)', fontsize=11)
    ax.set_title('Step 1 GF(2) Optimizations vs Baseline', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/step_1_gf2/results.png', dpi=150)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Plot saved as results/step_1_gf2/results.png")


def run_step2_experiment(sizes=None, density=0.5, kk_iterations=1, num_hashes=1, use_cuda=False):
    """Step 2: Benchmark 5 algorithms with dependent rounding + GF(2) methods"""
    if sizes is None:
        sizes = [4, 8, 16, 32]

    os.makedirs('results/step_2', exist_ok=True)

    times    = {alg: [] for alg in ['naive', 'strassen', 'bitslice', 'm4rm', 'kk', 'harris', 'harris_dr']}
    if use_cuda:
        times['cuda_exact'] = []
    failures = {'kk': [], 'harris': [], 'harris_dr': []}

    print(f"{'n':>4} | {'Naive(s)':>10} | {'Strassen(s)':>12} | {'Bitslice(s)':>12} | "
        f"{'M4RM(s)':>10} | {'KK(s)':>8} | {'Harris(s)':>10} | {'HarrisDR(s)':>12} | "
        f"{'KK fail':>8} | {'Harris fail':>12} | {'HarrisDR fail':>14}")
    print("-" * 162)

    for n in sizes:
        depth = max(2, int(np.log2(n)))

        A = make_matrix(n, density)
        B = make_matrix(n, density)
        C_exact = exact_bmm(A, B)
        C_exact_gf2 = exact_gf2_bmm(A, B)

        # Naive
        t = time.perf_counter()
        naive_bmm(A, B)
        times['naive'].append(time.perf_counter() - t)

        # Strassen
        t = time.perf_counter()
        strassen_bmm(A, B)
        times['strassen'].append(time.perf_counter() - t)

        # GF(2) Bitsliced
        t = time.perf_counter()
        C_bitslice = gf2_bitslice_bmm(A, B)
        times['bitslice'].append(time.perf_counter() - t)

        # Four Russians (M4RM)
        t = time.perf_counter()
        C_m4rm = gf2_m4rm_bmm(A, B, t=4)
        times['m4rm'].append(time.perf_counter() - t)

        # KK
        t = time.perf_counter()
        C_kk = kk(A, B, depth, iterations=kk_iterations)
        times['kk'].append(time.perf_counter() - t)
        failures['kk'].append(failure_rate(C_kk, C_exact))

        # Harris
        oversample = max(2, n // (2 ** depth))
        t = time.perf_counter()
        C_h = harris(A, B, depth, oversample=oversample)
        times['harris'].append(time.perf_counter() - t)
        failures['harris'].append(failure_rate(C_h, C_exact))

        if use_cuda:
            C_cuda, t_cuda = benchmark_exact_bmm_cuda(A, B)
            if t_cuda is None:
                raise RuntimeError("--use-cuda was provided but CuPy/CUDA is unavailable.")
            times['cuda_exact'].append(t_cuda)
            if not np.array_equal(C_cuda, C_exact):
                print("Warning: CUDA exact result differs from CPU exact_bmm")

        t = time.perf_counter()
        C_dr = harris_dependent_rounding(A, B, depth, oversample=oversample)
        times['harris_dr'].append(time.perf_counter() - t)
        failures['harris_dr'].append(failure_rate(C_dr, C_exact))

        print(f"{n:>4} | "
              f"{times['naive'][-1]:>10.5f} | "
              f"{times['strassen'][-1]:>12.5f} | "
              f"{times['bitslice'][-1]:>12.5f} | "
              f"{times['m4rm'][-1]:>10.5f} | "
              f"{times['kk'][-1]:>8.5f} | "
              f"{times['harris'][-1]:>10.5f} | "
              f"{times['harris_dr'][-1]:>12.5f} | "
              f"{failures['kk'][-1]:>8.3f} | "
              f"{failures['harris'][-1]:>12.3f} | "
              f"{failures['harris_dr'][-1]:>14.3f}")

        if not np.array_equal(C_bitslice, C_exact_gf2):
            print("Warning: bitslice result differs from exact_gf2_bmm")
        if not np.array_equal(C_m4rm, C_exact_gf2):
            print("Warning: M4RM result differs from exact_gf2_bmm")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(sizes, times['naive'],    'o-', color='red',    label='Naive O(n³)')
    ax1.plot(sizes, times['strassen'], 's-', color='blue',   label='Strassen (NumPy)')
    ax1.plot(sizes, times['bitslice'], 'x-', color='purple', label='GF(2) Bitslice')
    ax1.plot(sizes, times['m4rm'],     'P-', color='black',  label='GF(2) M4RM')
    ax1.plot(sizes, times['kk'],       '^-', color='green',  label='KK')
    ax1.plot(sizes, times['harris'],   'D-', color='orange', label='Harris 2023')
    ax1.plot(sizes, times['harris_dr'], '*-', color='teal',  label='Harris DR (Sec 8)')
    if use_cuda:
        ax1.plot(sizes, times['cuda_exact'], 'o--', color='magenta', label='CUDA exact')
    ax1.set_xlabel('Matrix size n')
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Runtime Comparison (Step 2)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(sizes, failures['kk'],     '^-', color='green',  label='KK')
    ax2.plot(sizes, failures['harris'], 'D-', color='orange', label='Harris 2023')
    ax2.plot(sizes, failures['harris_dr'], '*-', color='teal', label='Harris DR (Sec 8)')
    ax2.axhline(y=0, color='gray', linestyle='--', label='Naive/Strassen (exact)')
    ax2.set_xlabel('Matrix size n')
    ax2.set_ylabel('Failure rate')
    ax2.set_title('Failure Rate Comparison (Step 2)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/step_2/results.png', dpi=150)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("\nPlot saved as results/step_2/results.png")


def run_step3_snap_experiment(kk_iterations=1):
    """Step 3 SNAP: Benchmark on two real-world graphs — ca-GrQc and ego-Facebook."""

    os.makedirs('results/step_3_snap', exist_ok=True)

    datasets = [
        {
            'url':      'https://snap.stanford.edu/data/ca-GrQc.txt.gz',
            'filepath': 'ca-GrQc.txt',
            'label':    'ca-GrQc (Collaboration)',
            'tag':      'cagrqc',
        },
        {
            'url':      'https://snap.stanford.edu/data/facebook_combined.txt.gz',
            'filepath': 'facebook_combined.txt',
            'label':    'ego-Facebook',
            'tag':      'facebook',
        },
    ]

    # We will collect per-dataset summary for a final combined comparison
    dataset_summaries = {}

    for ds in datasets:
        download_snap_graph(ds['url'], ds['filepath'])
        print(f"\n{'='*60}")
        print(f"Dataset: {ds['label']}")
        print(f"{'='*60}")

        all_sizes     = []
        all_kk_t,  all_harris_t,  all_dr_t                = [], [], []
        all_bitslice_t, all_m4rm_t                         = [], []
        all_kk_f,  all_harris_f,  all_dr_f                 = [], [], []

        last_results = {}
        last_n_orig  = None
        last_A       = None

        print(f"\n{'n':>4} | {'Bitslice(s)':>12} | {'M4RM(s)':>10} | "
              f"{'KK(s)':>8} | {'Harris(s)':>10} | {'DR(s)':>8} | "
              f"{'KK fail':>8} | {'Harris fail':>12} | {'DR fail':>8}")
        print("-" * 95)

        for max_nodes in [8, 16, 32, 64]:
            A, n, n_orig = load_snap_adjacency(ds['filepath'], max_nodes=max_nodes)
            B = A.copy()
            depth      = max(2, int(np.log2(n)))
            C_exact    = exact_bmm(A, B)
            oversample = max(2, n // (2 ** depth))

            results = {}

            t = time.perf_counter()
            gf2_bitslice_bmm(A, B)
            results['bitslice'] = {'time': time.perf_counter() - t, 'fail': 0.0}

            t = time.perf_counter()
            gf2_m4rm_bmm(A, B, t=4)
            results['m4rm'] = {'time': time.perf_counter() - t, 'fail': 0.0}

            t = time.perf_counter()
            C_kk = kk(A, B, depth, iterations=kk_iterations)
            results['kk'] = {
                'time': time.perf_counter() - t,
                'fail': failure_rate(C_kk, C_exact)
            }

            t = time.perf_counter()
            C_h = harris(A, B, depth, oversample=oversample)
            results['harris'] = {
                'time': time.perf_counter() - t,
                'fail': failure_rate(C_h, C_exact)
            }

            t = time.perf_counter()
            C_dr = harris_dependent_rounding(A, B, depth, oversample=oversample)
            results['harris_dr'] = {
                'time': time.perf_counter() - t,
                'fail': failure_rate(C_dr, C_exact)
            }

            print(f"{n:>4} | "
                  f"{results['bitslice']['time']:>12.4f} | "
                  f"{results['m4rm']['time']:>10.4f} | "
                  f"{results['kk']['time']:>8.4f} | "
                  f"{results['harris']['time']:>10.4f} | "
                  f"{results['harris_dr']['time']:>8.4f} | "
                  f"{results['kk']['fail']:>8.3f} | "
                  f"{results['harris']['fail']:>12.3f} | "
                  f"{results['harris_dr']['fail']:>8.3f}")

            all_sizes.append(n)
            all_bitslice_t.append(results['bitslice']['time'])
            all_m4rm_t.append(results['m4rm']['time'])
            all_kk_t.append(results['kk']['time'])
            all_harris_t.append(results['harris']['time'])
            all_dr_t.append(results['harris_dr']['time'])
            all_kk_f.append(results['kk']['fail'])
            all_harris_f.append(results['harris']['fail'])
            all_dr_f.append(results['harris_dr']['fail'])

            last_results = results
            last_n_orig  = n_orig
            last_A       = A

        # Save per-dataset summary for combined plot
        dataset_summaries[ds['tag']] = {
            'label':      ds['label'],
            'sizes':      all_sizes,
            'kk_f':       all_kk_f,
            'harris_f':   all_harris_f,
            'dr_f':       all_dr_f,
            'kk_t':       all_kk_t,
            'harris_t':   all_harris_t,
            'dr_t':       all_dr_t,
        }

        # ── Per-dataset Figure 1: line plots ──
        tag = ds['tag']
        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig1.suptitle(f'{ds["label"]} — Results Across Sizes (Step 3)', fontsize=13)

        ax1.plot(all_sizes, all_bitslice_t, 'x-', color='purple', label='GF(2) Bitslice')
        ax1.plot(all_sizes, all_m4rm_t,     'P-', color='black',  label='GF(2) M4RM')
        ax1.plot(all_sizes, all_kk_t,       '^-', color='green',  label='KK')
        ax1.plot(all_sizes, all_harris_t,   'D-', color='orange', label='Harris 2023')
        ax1.plot(all_sizes, all_dr_t,       '*-', color='teal',   label='Harris DR (Sec 8)')
        ax1.set_xlabel('Matrix size n')
        ax1.set_ylabel('Time (seconds)')
        ax1.set_title('Runtime vs Size')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(all_sizes, all_kk_f,     '^-', color='green',  label='KK')
        ax2.plot(all_sizes, all_harris_f, 'D-', color='orange', label='Harris 2023')
        ax2.plot(all_sizes, all_dr_f,     '*-', color='teal',   label='Harris DR (Sec 8)')
        ax2.axhline(y=0, color='gray', linestyle='--', label='Exact (reference)')
        ax2.set_xlabel('Matrix size n')
        ax2.set_ylabel('Failure rate')
        ax2.set_title('Failure Rate vs Size')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'results/step_3_snap/{tag}_results.png', dpi=150, bbox_inches='tight')
        if 'agg' not in plt.get_backend().lower():
            plt.show()
        print(f"Saved: results/step_3_snap/{tag}_results.png")

        # ── Per-dataset Figure 2: bar chart at n=64 ──
        alg_names  = list(last_results.keys())
        times_list = [last_results[a]['time'] for a in alg_names]
        fails_list = [last_results[a].get('fail', 0.0) for a in alg_names]
        colors     = ['purple', 'black', 'green', 'orange', 'teal']
        density_val = last_A[:last_n_orig, :last_n_orig].sum() / (last_n_orig * last_n_orig)

        fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(13, 6))
        fig2.suptitle(
            f'{ds["label"]} — n={last_n_orig} (density={density_val:.4f}, Step 3)',
            fontsize=12, y=1.01
        )

        bars = ax3.bar(alg_names, times_list, color=colors, alpha=0.8, edgecolor='black')
        ax3.set_xlabel('Algorithm')
        ax3.set_ylabel('Time (seconds)')
        ax3.set_title(f'Runtime (n={last_n_orig})')
        ax3.grid(True, alpha=0.3, axis='y')
        for bar, tv in zip(bars, times_list):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{tv:.3f}s', ha='center', va='bottom', fontsize=9)

        bars2 = ax4.bar(alg_names, fails_list, color=colors, alpha=0.8, edgecolor='black')
        ax4.set_xlabel('Algorithm')
        ax4.set_ylabel('Failure rate')
        ax4.set_title(f'Failure Rate (n={last_n_orig})')
        ax4.set_ylim(0, 1.0)
        ax4.axhline(y=0, color='gray', linestyle='--', linewidth=1)
        ax4.grid(True, alpha=0.3, axis='y')
        for bar, fv in zip(bars2, fails_list):
            ax4.text(bar.get_x() + bar.get_width()/2, fv + 0.02,
                     f'{fv:.3f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(f'results/step_3_snap/{tag}_bar.png', dpi=150, bbox_inches='tight')
        if 'agg' not in plt.get_backend().lower():
            plt.show()
        print(f"Saved: results/step_3_snap/{tag}_bar.png")

    # ── Combined Figure: failure rate comparison across both datasets ──
    fig3, (ax5, ax6) = plt.subplots(1, 2, figsize=(14, 5))
    fig3.suptitle('Failure Rate Comparison — ca-GrQc vs ego-Facebook (Step 3)', fontsize=13)

    styles = {
        'cagrqc':   {'ls': '-',  'marker': 'o'},
        'facebook': {'ls': '--', 'marker': 's'},
    }

    for tag, s in dataset_summaries.items():
        ax5.plot(s['sizes'], s['kk_f'],
                 color='green', marker=styles[tag]['marker'],
                 ls=styles[tag]['ls'], label=f"KK — {s['label']}")
        ax5.plot(s['sizes'], s['harris_f'],
                 color='orange', marker=styles[tag]['marker'],
                 ls=styles[tag]['ls'], label=f"Harris — {s['label']}")
        ax5.plot(s['sizes'], s['dr_f'],
                 color='teal', marker=styles[tag]['marker'],
                 ls=styles[tag]['ls'], label=f"Harris DR — {s['label']}")

    ax5.axhline(y=0, color='gray', linestyle=':', label='Exact (reference)')
    ax5.set_xlabel('Matrix size n')
    ax5.set_ylabel('Failure rate')
    ax5.set_title('Failure Rate vs Size')
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)

    for tag, s in dataset_summaries.items():
        ax6.plot(s['sizes'], s['kk_t'],
                 color='green', marker=styles[tag]['marker'],
                 ls=styles[tag]['ls'], label=f"KK — {s['label']}")
        ax6.plot(s['sizes'], s['harris_t'],
                 color='orange', marker=styles[tag]['marker'],
                 ls=styles[tag]['ls'], label=f"Harris — {s['label']}")
        ax6.plot(s['sizes'], s['dr_t'],
                 color='teal', marker=styles[tag]['marker'],
                 ls=styles[tag]['ls'], label=f"Harris DR — {s['label']}")

    ax6.set_xlabel('Matrix size n')
    ax6.set_ylabel('Time (seconds)')
    ax6.set_title('Runtime vs Size')
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/step_3_snap/combined_comparison.png', dpi=150, bbox_inches='tight')
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/step_3_snap/combined_comparison.png")

    return dataset_summaries


def run_step_snap_accuracy_experiment(sizes=None, kk_iterations=1):
    """SNAP stepwise metrics: save per-step accuracy and failure-rate tables/plots."""
    if sizes is None:
        sizes = [8, 16, 32, 64]

    datasets = [
        {
            'url':      'https://snap.stanford.edu/data/ca-GrQc.txt.gz',
            'filepath': 'ca-GrQc.txt',
            'label':    'ca-GrQc (Collaboration)',
            'tag':      'cagrqc',
        },
        {
            'url':      'https://snap.stanford.edu/data/facebook_combined.txt.gz',
            'filepath': 'facebook_combined.txt',
            'label':    'ego-Facebook',
            'tag':      'facebook',
        },
    ]

    # Reuse existing step folders so results are saved stepwise like timing outputs.
    os.makedirs('results/step_1', exist_ok=True)
    os.makedirs('results/step_1_gf2', exist_ok=True)
    os.makedirs('results/step_2', exist_ok=True)
    os.makedirs('results/step_3_snap', exist_ok=True)
    os.makedirs('results/step_4_high_order', exist_ok=True)

    step_algorithms = {
        'step_1': ['naive', 'strassen', 'kk', 'harris'],
        'step_1_gf2': ['bitslice', 'm4rm'],
        'step_2': ['naive', 'strassen', 'bitslice', 'm4rm', 'kk', 'harris', 'harris_dr'],
        'step_3_snap': ['bitslice', 'm4rm', 'kk', 'harris', 'harris_dr'],
        'step_4_high': ['strassen', 'bitslice', 'm4rm', 'kk', 'harris', 'harris_dr'],
    }

    step_labels = {
        'step_1': 'Step 1',
        'step_1_gf2': 'Step 1 GF(2)',
        'step_2': 'Step 2',
        'step_3_snap': 'Step 3 SNAP',
        'step_4_high': 'Step 4 High-Order',
    }

    colors = {
        'naive': 'red',
        'strassen': 'blue',
        'bitslice': 'purple',
        'm4rm': 'black',
        'kk': 'green',
        'harris': 'orange',
        'harris_dr': 'teal',
    }

    pretty = {
        'naive': 'Naive',
        'strassen': 'Strassen',
        'bitslice': 'GF(2) Bitslice',
        'm4rm': 'GF(2) M4RM',
        'kk': 'KK',
        'harris': 'Harris 2023',
        'harris_dr': 'Harris DR',
    }

    # accuracy_data/failure_data[step][dataset_tag][algorithm] -> list across sizes
    accuracy_data = {
        step: {
            ds['tag']: {alg: [] for alg in algs}
            for ds in datasets
        }
        for step, algs in step_algorithms.items()
    }
    failure_data = {
        step: {
            ds['tag']: {alg: [] for alg in algs}
            for ds in datasets
        }
        for step, algs in step_algorithms.items()
    }

    n_values = {ds['tag']: [] for ds in datasets}

    for ds in datasets:
        download_snap_graph(ds['url'], ds['filepath'])
        print(f"\n{'='*60}")
        print(f"SNAP Accuracy Dataset: {ds['label']}")
        print(f"{'='*60}")

        for max_nodes in sizes:
            A, n, _ = load_snap_adjacency(ds['filepath'], max_nodes=max_nodes)
            B = A.copy()

            depth = max(2, int(np.log2(n)))
            oversample = max(2, n // (2 ** depth))
            C_exact = exact_bmm(A, B)
            C_exact_gf2 = exact_gf2_bmm(A, B)

            C_naive = naive_bmm(A, B)
            C_strassen = strassen_bmm(A, B)
            C_bitslice = gf2_bitslice_bmm(A, B)
            C_m4rm = gf2_m4rm_bmm(A, B, t=4)
            C_kk = kk(A, B, depth, iterations=kk_iterations)
            C_h = harris(A, B, depth, oversample=oversample)
            C_dr = harris_dependent_rounding(A, B, depth, oversample=oversample)

            acc = {
                'naive': accuracy_rate(C_naive, C_exact),
                'strassen': accuracy_rate(C_strassen, C_exact),
                'bitslice': accuracy_rate(C_bitslice, C_exact_gf2),
                'm4rm': accuracy_rate(C_m4rm, C_exact_gf2),
                'kk': accuracy_rate(C_kk, C_exact),
                'harris': accuracy_rate(C_h, C_exact),
                'harris_dr': accuracy_rate(C_dr, C_exact),
            }
            fail = {
                'naive': 1.0 - acc['naive'],
                'strassen': 1.0 - acc['strassen'],
                'bitslice': 1.0 - acc['bitslice'],
                'm4rm': 1.0 - acc['m4rm'],
                'kk': 1.0 - acc['kk'],
                'harris': 1.0 - acc['harris'],
                'harris_dr': 1.0 - acc['harris_dr'],
            }

            n_values[ds['tag']].append(n)
            for step, algs in step_algorithms.items():
                for alg in algs:
                    accuracy_data[step][ds['tag']][alg].append(acc[alg])
                    failure_data[step][ds['tag']][alg].append(fail[alg])

    # Save tables + plots per step, mirroring speed-result style.
    outputs = {
        'step_1': {
            'txt': 'results/step_1/step_1_snap_accuracy_results.txt',
            'png': 'results/step_1/step_1_snap_accuracy.png',
            'fail_txt': 'results/step_1/step_1_snap_failure_results.txt',
            'fail_png': 'results/step_1/step_1_snap_failure.png',
        },
        'step_1_gf2': {
            'txt': 'results/step_1_gf2/step_1_gf2_snap_accuracy_results.txt',
            'png': 'results/step_1_gf2/step_1_gf2_snap_accuracy.png',
            'fail_txt': 'results/step_1_gf2/step_1_gf2_snap_failure_results.txt',
            'fail_png': 'results/step_1_gf2/step_1_gf2_snap_failure.png',
        },
        'step_2': {
            'txt': 'results/step_2/step_2_snap_accuracy_results.txt',
            'png': 'results/step_2/step_2_snap_accuracy.png',
            'fail_txt': 'results/step_2/step_2_snap_failure_results.txt',
            'fail_png': 'results/step_2/step_2_snap_failure.png',
        },
        'step_3_snap': {
            'txt': 'results/step_3_snap/step_3_snap_accuracy_results.txt',
            'png': 'results/step_3_snap/step_3_snap_accuracy.png',
            'fail_txt': 'results/step_3_snap/step_3_snap_failure_results.txt',
            'fail_png': 'results/step_3_snap/step_3_snap_failure.png',
        },
        'step_4_high': {
            'txt': 'results/step_4_high_order/step_4_snap_accuracy_results.txt',
            'png': 'results/step_4_high_order/step_4_snap_accuracy.png',
            'fail_txt': 'results/step_4_high_order/step_4_snap_failure_results.txt',
            'fail_png': 'results/step_4_high_order/step_4_snap_failure.png',
        },
    }

    for step, spec in outputs.items():
        algs = step_algorithms[step]

        lines = []
        lines.append(f"{step_labels[step]} SNAP Accuracy Results")
        lines.append("=" * 72)
        lines.append("")

        for ds in datasets:
            tag = ds['tag']
            lines.append(f"Dataset: {ds['label']}")
            header = ['n'] + [pretty[a] for a in algs]
            lines.append(" | ".join(header))
            lines.append("-" * max(72, len(" | ".join(header))))

            for i, n in enumerate(n_values[tag]):
                row = [f"{n}"] + [f"{accuracy_data[step][tag][a][i]:.4f}" for a in algs]
                lines.append(" | ".join(row))
            lines.append("")

        with open(spec['txt'], 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")
        print(f"Saved: {spec['txt']}")

        fail_lines = []
        fail_lines.append(f"{step_labels[step]} SNAP Failure Rate Results")
        fail_lines.append("=" * 72)
        fail_lines.append("")

        for ds in datasets:
            tag = ds['tag']
            fail_lines.append(f"Dataset: {ds['label']}")
            header = ['n'] + [pretty[a] for a in algs]
            fail_lines.append(" | ".join(header))
            fail_lines.append("-" * max(72, len(" | ".join(header))))

            for i, n in enumerate(n_values[tag]):
                row = [f"{n}"] + [f"{failure_data[step][tag][a][i]:.4f}" for a in algs]
                fail_lines.append(" | ".join(row))
            fail_lines.append("")

        with open(spec['fail_txt'], 'w', encoding='utf-8') as f:
            f.write("\n".join(fail_lines) + "\n")
        print(f"Saved: {spec['fail_txt']}")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        fig.suptitle(f"{step_labels[step]} - SNAP Accuracy vs Size", fontsize=13)

        for ax, ds in zip(axes, datasets):
            tag = ds['tag']
            x_vals = n_values[tag]
            for alg in algs:
                ax.plot(x_vals, accuracy_data[step][tag][alg], marker='o',
                        color=colors[alg], label=pretty[alg])
            ax.set_title(ds['label'])
            ax.set_xlabel('Matrix size n')
            ax.set_ylabel('Accuracy (1 - failure rate)')
            ax.set_ylim(0.0, 1.02)
            ax.grid(True, alpha=0.3)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=min(4, len(algs)), fontsize=9)
        plt.tight_layout(rect=[0, 0.08, 1, 1])
        plt.savefig(spec['png'], dpi=150, bbox_inches='tight')
        if 'agg' not in plt.get_backend().lower():
            plt.show()
        print(f"Saved: {spec['png']}")

        fig_fail, axes_fail = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        fig_fail.suptitle(f"{step_labels[step]} - SNAP Failure Rate vs Size", fontsize=13)

        for ax, ds in zip(axes_fail, datasets):
            tag = ds['tag']
            x_vals = n_values[tag]
            for alg in algs:
                ax.plot(x_vals, failure_data[step][tag][alg], marker='o',
                        color=colors[alg], label=pretty[alg])
            ax.set_title(ds['label'])
            ax.set_xlabel('Matrix size n')
            ax.set_ylabel('Failure rate')
            ax.set_ylim(0.0, 1.0)
            ax.grid(True, alpha=0.3)

        handles_fail, labels_fail = axes_fail[0].get_legend_handles_labels()
        fig_fail.legend(handles_fail, labels_fail, loc='lower center',
                        ncol=min(4, len(algs)), fontsize=9)
        plt.tight_layout(rect=[0, 0.08, 1, 1])
        plt.savefig(spec['fail_png'], dpi=150, bbox_inches='tight')
        if 'agg' not in plt.get_backend().lower():
            plt.show()
        print(f"Saved: {spec['fail_png']}")

    return accuracy_data, failure_data

def run_step4_high_order_experiment(sizes, density=0.2, use_cuda=False, naive_max_n=256):
    """Step 4 High-order: Benchmark algorithms at higher dimensions + GF(2) methods"""
    os.makedirs('results/step_4_high_order', exist_ok=True)
    
    times = {alg: [] for alg in ['naive', 'strassen', 'bitslice', 'm4rm', 'kk', 'harris', 'harris_dr']}
    failures = {alg: [] for alg in ['kk', 'harris', 'harris_dr']}

    print(f"\n{'n':>6} | {'Bitslice(s)':>12} | {'M4RM(s)':>10} | {'Strassen(s)':>12} | "
          f"{'KK(s)':>8} | {'Harris(s)':>10} | {'DR(s)':>8} | "
          f"{'KK fail':>8} | {'Harris fail':>12} | {'DR fail':>8}")
    print("-" * 130)

    for n in sizes:
        A = make_matrix(n, density)
        B = make_matrix(n, density)

        n_pad = 1
        while n_pad < n:
            n_pad *= 2

        if n_pad != n:
            A_prob = np.zeros((n_pad, n_pad), dtype=np.int32)
            B_prob = np.zeros((n_pad, n_pad), dtype=np.int32)
            A_prob[:n, :n] = A
            B_prob[:n, :n] = B
        else:
            A_prob = A
            B_prob = B

        depth = max(2, int(np.log2(n_pad)))
        C_exact = exact_bmm(A, B)
        C_exact_gf2 = exact_gf2_bmm(A, B)
        oversample = max(2, n_pad // (2 ** depth))

        row = [n]

        # GF(2) Bitsliced
        t = time.perf_counter()
        C_bitslice = gf2_bitslice_bmm(A, B)
        t_bitslice = time.perf_counter() - t
        times['bitslice'].append(t_bitslice)
        row.append(f"{t_bitslice:>12.4f}")

        # Four Russians (M4RM)
        t = time.perf_counter()
        C_m4rm = gf2_m4rm_bmm(A, B, t=4)
        t_m4rm = time.perf_counter() - t
        times['m4rm'].append(t_m4rm)
        row.append(f"{t_m4rm:>10.4f}")

        # Strassen (only if n <= naive_max_n since it's still O(n^log_2(7)))
        if n <= naive_max_n:
            t = time.perf_counter()
            C_strassen = strassen_bmm(A, B)
            t_strassen = time.perf_counter() - t
            times['strassen'].append(t_strassen)
            row.append(f"{t_strassen:>12.4f}")
        else:
            times['strassen'].append(np.nan)
            row.append(f"{'N/A':>12}")

        # Naive (only for small n)
        if n <= naive_max_n:
            t = time.perf_counter()
            C_naive = naive_bmm(A, B)
            times['naive'].append(time.perf_counter() - t)
        else:
            times['naive'].append(np.nan)

        # KK
        t = time.perf_counter()
        C_kk = kk(A_prob, B_prob, depth, iterations=1)
        t_kk = time.perf_counter() - t
        times['kk'].append(t_kk)
        failures['kk'].append(failure_rate(C_kk[:n, :n], C_exact))
        row.append(f"{t_kk:>8.4f}")

        # Harris
        t = time.perf_counter()
        C_h = harris(A_prob, B_prob, depth, oversample=oversample)
        t_harris = time.perf_counter() - t
        times['harris'].append(t_harris)
        failures['harris'].append(failure_rate(C_h[:n, :n], C_exact))
        row.append(f"{t_harris:>10.4f}")

        # Harris DR
        t = time.perf_counter()
        C_dr = harris_dependent_rounding(A_prob, B_prob, depth, oversample=oversample)
        t_dr = time.perf_counter() - t
        times['harris_dr'].append(t_dr)
        failures['harris_dr'].append(failure_rate(C_dr[:n, :n], C_exact))
        row.append(f"{t_dr:>8.4f}")

        row.append(f"{failures['kk'][-1]:>8.3f}")
        row.append(f"{failures['harris'][-1]:>12.3f}")
        row.append(f"{failures['harris_dr'][-1]:>8.3f}")

        print(f"{n:>6} | " + " | ".join(str(x) for x in row[1:]))

    # ── FIGURE 1: Runtime line plots ──
    fig1, ax1 = plt.subplots(figsize=(11, 6))
    fig1.suptitle('High-order Matrices — Runtime vs Size (Step 4)', fontsize=13)

    ax1.plot(sizes, times['bitslice'], 'x-', color='purple', label='GF(2) Bitslice')
    ax1.plot(sizes, times['m4rm'],     'P-', color='black',  label='GF(2) M4RM')
    ax1.plot([n for n, t in zip(sizes, times['strassen']) if not np.isnan(t)],
             [t for t in times['strassen'] if not np.isnan(t)],
             's-', color='red', label='Strassen')
    valid_naive = [(n, t) for n, t in zip(sizes, times['naive']) if not np.isnan(t)]
    if valid_naive:
        ns_v, ts_v = zip(*valid_naive)
        ax1.plot(ns_v, ts_v, 'o-', color='red', label='Naive O(n³)')
    ax1.plot(sizes, times['kk'],       '^-', color='green',  label='KK')
    ax1.plot(sizes, times['harris'],   'D-', color='orange', label='Harris 2023')
    ax1.plot(sizes, times['harris_dr'], '*-', color='teal',   label='Harris DR (Sec 8)')
    ax1.set_xlabel('Matrix size n')
    ax1.set_ylabel('Time (seconds)')
    ax1.set_yscale('log')
    ax1.set_xscale('log')
    ax1.set_title('Runtime vs Size (High-order, log scale)')
    ax1.legend()
    ax1.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('results/step_4_high_order/runtime_high_order.png', dpi=150, bbox_inches='tight')
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/step_4_high_order/runtime_high_order.png")

    # ── FIGURE 2: Failure rate line plots ──
    fig2, ax2 = plt.subplots(figsize=(11, 6))
    fig2.suptitle('High-order Matrices — Failure Rate vs Size (Step 4)', fontsize=13)

    ax2.plot(sizes, failures['kk'],       '^-', color='green',  label='KK')
    ax2.plot(sizes, failures['harris'],   'D-', color='orange', label='Harris 2023')
    ax2.plot(sizes, failures['harris_dr'], '*-', color='teal',   label='Harris DR (Sec 8)')
    ax2.axhline(y=0, color='gray', linestyle='--', label='Exact (GF(2) reference)')
    ax2.set_xlabel('Matrix size n')
    ax2.set_ylabel('Failure rate')
    ax2.set_title('Failure Rate vs Size (High-order)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/step_4_high_order/failure_high_order.png', dpi=150, bbox_inches='tight')
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/step_4_high_order/failure_high_order.png")

    return times, failures



def run_step4_gpu_exact_experiment(sizes, density=0.1, warmup=2, repeats=3):
    if cp is None:
        raise RuntimeError("GPU exact scaling mode requires CuPy. Install cupy-cuda12x.")

    os.makedirs('results/step_4_cuda', exist_ok=True)
    print(f"\n{'n':>6} | {'CPU exact avg(s)':>16} | {'CUDA exact avg(s)':>17} | {'Diff CPU-CUDA (s)':>18}")
    print("-" * 70)

    cpu_times = []
    cuda_times = []
    runtime_diffs = []

    for n in sizes:
        A = make_matrix(n, density)
        B = make_matrix(n, density)

        # CPU average timing
        cpu_runs = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            exact_bmm(A, B)
            cpu_runs.append(time.perf_counter() - t0)
        t_cpu = float(np.mean(cpu_runs))

        # GPU setup and warmup to remove first-call overhead from measured runs
        A_gpu = cp.asarray(A, dtype=cp.int8)
        B_gpu = cp.asarray(B, dtype=cp.int8)
        for _ in range(warmup):
            _ = (A_gpu @ B_gpu) > 0
        cp.cuda.Stream.null.synchronize()

        # GPU average timing using CUDA events
        cuda_runs = []
        for _ in range(repeats):
            start = cp.cuda.Event()
            end = cp.cuda.Event()
            start.record()
            _ = (A_gpu @ B_gpu) > 0
            end.record()
            end.synchronize()
            cuda_runs.append(cp.cuda.get_elapsed_time(start, end) / 1000.0)
        t_cuda = float(np.mean(cuda_runs))

        runtime_diff = t_cpu - t_cuda

        cpu_times.append(t_cpu)
        cuda_times.append(t_cuda)
        runtime_diffs.append(runtime_diff)

        print(f"{n:>6} | {t_cpu:>16.6f} | {t_cuda:>17.6f} | {runtime_diff:>18.6f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(sizes, cpu_times, 'o-', color='tab:blue', label='CPU exact avg')
    ax1.plot(sizes, cuda_times, 's-', color='tab:orange', label='CUDA exact avg')
    ax1.set_yscale('log')
    ax1.set_xlabel('Matrix size n')
    ax1.set_ylabel('Time (seconds, log scale)')
    ax1.set_title('CPU vs CUDA Exact Runtime')
    ax1.grid(True, alpha=0.3, which='both')
    ax1.legend()

    ax2.plot(sizes, runtime_diffs, 'd-', color='tab:green', label='CPU-CUDA runtime difference')
    ax2.axhline(0.0, color='gray', linestyle='--', linewidth=1)
    ax2.set_xlabel('Matrix size n')
    ax2.set_ylabel('Time difference (seconds)')
    ax2.set_title('Runtime Difference Between Algorithms')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig('results/step_4_cuda/gpu_exact_scaling.png', dpi=170)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/step_4_cuda/gpu_exact_scaling.png")


def _parse_sizes(raw):
    return [int(x.strip()) for x in raw.split(',') if x.strip()]


def main():
    parser = argparse.ArgumentParser(description='Opportunistic BMM experiments')
    parser.add_argument('--mode', choices=['step_1', 'step_1_gf2', 'step_2', 'step_3_snap', 'step_snap_accuracy', 'step_4_high', 'step_4_cuda', 'all'], default='step_2')
    parser.add_argument('--sizes', default='4,8,16,32',
                        help='Comma-separated matrix sizes (used by step_1/step_2/step_4_high mode).')
    parser.add_argument('--density', type=float, default=0.5)
    parser.add_argument('--kk-iterations', type=int, default=1,
                        help='KK boosting passes. Default=1 (no redundant reruns).')
    parser.add_argument('--num-hashes', type=int, default=1,
                        help='Balanced hash repeats. Default=1 (single pass).')
    parser.add_argument('--use-cuda', action='store_true',
                        help='Enable CUDA exact BMM via CuPy.')
    parser.add_argument('--naive-max-n', type=int, default=256,
                        help='Largest n for running naive_bmm in step_4_high mode (larger sizes are skipped).')
    parser.add_argument('--warmup', type=int, default=2,
                        help='GPU warmup runs for step_4_cuda mode.')
    parser.add_argument('--repeats', type=int, default=3,
                        help='Averaged repeats for timing in step_4_cuda mode.')
    args = parser.parse_args()

    sizes = _parse_sizes(args.sizes)

    if args.mode in ('step_1', 'all'):
        run_step1_experiment(
            sizes=sizes,
            density=args.density,
            kk_iterations=args.kk_iterations,
        )

    if args.mode in ('step_1_gf2', 'all'):
        run_step1_gf2_experiment(
            sizes=sizes,
            density=args.density,
        )

    if args.mode in ('step_2', 'all'):
        run_step2_experiment(
            sizes=sizes,
            density=args.density,
            kk_iterations=args.kk_iterations,
            num_hashes=args.num_hashes,
            use_cuda=args.use_cuda,
        )

    if args.mode in ('step_3_snap', 'all'):
        run_step3_snap_experiment(kk_iterations=args.kk_iterations)

    if args.mode in ('step_snap_accuracy', 'all'):
        run_step_snap_accuracy_experiment(
            sizes=sizes,
            kk_iterations=args.kk_iterations,
        )

    if args.mode in ('step_4_high', 'all'):
        run_step4_high_order_experiment(
            sizes=sizes,
            density=args.density,
            use_cuda=args.use_cuda,
            naive_max_n=args.naive_max_n,
        )

    if args.mode in ('step_4_cuda', 'all'):
        run_step4_gpu_exact_experiment(
            sizes=sizes,
            density=args.density,
            warmup=args.warmup,
            repeats=args.repeats,
        )


if __name__ == '__main__':
    main()

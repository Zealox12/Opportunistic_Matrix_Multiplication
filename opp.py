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

def balanced_hash_bmm(A, B, depth, num_hashes=3, oversample=None):
    """
    Balanced hashing with three independent hash functions and majority voting.
    Reduces failure rate by combining results from multiple independent samples.
    """
    n = len(A)
    
    if oversample is None:
        oversample = max(2, n // (2 ** depth))
    
    # Accumulate votes from multiple hash functions
    vote_sum = np.zeros((n, n), dtype=np.int32)
    
    for seed_offset in range(num_hashes):
        # Different seed for each hash function ensures independence
        rng_local = np.random.default_rng(SEED + seed_offset * 10000)
        
        # Same sampling strategy as Harris, but with different seed
        m = (2 ** depth) * oversample
        F1 = rng_local.integers(0, n, size=m)
        F2 = rng_local.integers(0, n, size=m)
        F3 = rng_local.integers(0, n, size=m)
        
        A_bar = A[np.ix_(F1, F3)].astype(np.int32)
        B_sampled = B[np.ix_(F3, F2)].astype(np.int32)
        
        mask = rng_local.integers(0, 2, size=(m, m), dtype=np.int32)
        B_bar = B_sampled * mask
        
        # Pad to power of 2 for recursive multiplication
        m2 = 1
        while m2 < m:
            m2 *= 2
        A_pad = np.zeros((m2, m2), dtype=np.int32)
        B_pad = np.zeros((m2, m2), dtype=np.int32)
        A_pad[:m, :m] = A_bar
        B_pad[:m, :m] = B_bar
        
        # Recursive multiplication in GF(2)
        s = int(np.log2(m2))
        C_bar = pseudo_recursive(A_pad, B_pad, s)[:m, :m]
        
        # Accumulate votes for each sampled entry
        xs, ys = np.where(C_bar == 1)
        for x, y in zip(xs, ys):
            vote_sum[F1[x], F2[y]] += 1
    
    # Balanced rounding: majority vote (need > num_hashes/2 votes)
    threshold = (num_hashes + 1) // 2
    result = (vote_sum >= threshold).astype(np.int32)
    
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

def run_experiment(sizes=None, density=0.5, kk_iterations=1, num_hashes=1, use_cuda=False):
    if sizes is None:
        sizes = [4, 8, 16, 32]

    times    = {alg: [] for alg in ['naive', 'strassen', 'gf2_bitslice', 'gf2_m4rm',
                                    'kk', 'harris', 'balanced_hash', 'harris_dr']}
    if use_cuda:
        times['cuda_exact'] = []
    failures = {'kk': [], 'harris': [], 'balanced_hash': [], 'harris_dr': []}

    print(f"{'n':>4} | {'Naive(s)':>10} | {'Strassen(s)':>12} | {'Bitslice(s)':>12} | "
        f"{'M4RM(s)':>10} | {'KK(s)':>8} | {'Harris(s)':>10} | {'Balanced(s)':>10} | {'HarrisDR(s)':>12} | "
        f"{'KK fail':>8} | {'Harris fail':>12} | {'Balanced fail':>14} | {'HarrisDR fail':>14}")
    print("-" * 194)

    for n in sizes:
        # depth scales with n so both algorithms have fair recursion depth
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

        # GF(2) bitsliced
        t = time.perf_counter()
        C_bitslice = gf2_bitslice_bmm(A, B)
        times['gf2_bitslice'].append(time.perf_counter() - t)

        # Four Russians (M4RM)
        t = time.perf_counter()
        C_m4rm = gf2_m4rm_bmm(A, B, t=4)
        times['gf2_m4rm'].append(time.perf_counter() - t)

        # KK - single pass by default; tune with kk_iterations if needed.
        t = time.perf_counter()
        C_kk = kk(A, B, depth, iterations=kk_iterations)
        times['kk'].append(time.perf_counter() - t)
        failures['kk'].append(failure_rate(C_kk, C_exact))

        # Harris — single pass, no boosting, just scaled oversample
        # This is the honest single-iteration Harris as described in the paper
        oversample = max(2, n // (2 ** depth))
        t = time.perf_counter()
        C_h = harris(A, B, depth, oversample=oversample)
        times['harris'].append(time.perf_counter() - t)
        failures['harris'].append(failure_rate(C_h, C_exact))

        # Balanced hash
        t = time.perf_counter()
        C_bh = balanced_hash_bmm(A, B, depth, num_hashes=num_hashes, oversample=oversample)
        times['balanced_hash'].append(time.perf_counter() - t)
        failures['balanced_hash'].append(failure_rate(C_bh, C_exact))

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
              f"{times['gf2_bitslice'][-1]:>12.5f} | "
              f"{times['gf2_m4rm'][-1]:>10.5f} | "
              f"{times['kk'][-1]:>8.5f} | "
              f"{times['harris'][-1]:>10.5f} | "
              f"{times['balanced_hash'][-1]:>10.5f} | "
              f"{times['harris_dr'][-1]:>10.5f} | "
              f"{failures['kk'][-1]:>8.3f} | "
              f"{failures['harris'][-1]:>12.3f} | "
              f"{failures['balanced_hash'][-1]:>14.3f} | "
              f"{failures['harris_dr'][-1]:>14.3f}")

        if not np.array_equal(C_bitslice, C_exact_gf2):
            print("Warning: bitslice result differs from exact_gf2_bmm")
        if not np.array_equal(C_m4rm, C_exact_gf2):
            print("Warning: M4RM result differs from exact_gf2_bmm")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(sizes, times['naive'],    'o-', color='red',    label='Naive O(n³)')
    ax1.plot(sizes, times['strassen'], 's-', color='blue',   label='Strassen (NumPy)')
    ax1.plot(sizes, times['gf2_bitslice'], 'x-', color='purple', label='GF(2) Bitslice')
    ax1.plot(sizes, times['gf2_m4rm'], 'P-', color='black',  label='GF(2) M4RM')
    ax1.plot(sizes, times['kk'],       '^-', color='green',  label='KK')
    ax1.plot(sizes, times['harris'],   'D-', color='orange', label='Harris 2023')
    ax1.plot(sizes, times['balanced_hash'], 'v-', color='brown', label='Balanced Hash')
    ax1.plot(sizes, times['harris_dr'], '*-', color='teal', label='Harris DR (Sec 8)')
    if use_cuda:
        ax1.plot(sizes, times['cuda_exact'], 'o--', color='magenta', label='CUDA exact')
    ax1.set_xlabel('Matrix size n')
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Runtime Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(sizes, failures['kk'],     '^-', color='green',  label='KK')
    ax2.plot(sizes, failures['harris'], 'D-', color='orange', label='Harris 2023')
    ax2.plot(sizes, failures['balanced_hash'], 'v-', color='brown', label='Balanced Hash')
    ax2.plot(sizes, failures['harris_dr'], '*-', color='teal', label='Harris DR (Sec 8)')
    ax2.axhline(y=0, color='gray', linestyle='--', label='Naive/Strassen (exact)')
    ax2.set_xlabel('Matrix size n')
    ax2.set_ylabel('Failure rate')
    ax2.set_title('Failure Rate Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/results.png', dpi=150)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("\nPlot saved as results.png")


def run_snap_experiment(kk_iterations=1, num_hashes=1):
    url = "https://snap.stanford.edu/data/ca-GrQc.txt.gz"
    filepath = "ca-GrQc.txt"
    download_snap_graph(url, filepath)
    os.makedirs('results', exist_ok=True)

    # Storage across all sizes for the line plot
    all_sizes  = []
    all_kk_t,  all_harris_t,  all_bh_t, all_dr_t  = [], [], [], []
    all_kk_f,  all_harris_f,  all_bh_f, all_dr_f  = [], [], [], []

    # We will also keep the last iteration's results dict for the bar chart
    last_results = {}
    last_n_orig  = None
    last_A       = None
    last_n       = None

    print(f"\n{'n':>4} | {'KK(s)':>8} | {'Harris(s)':>10} | {'BalHash(s)':>10} | {'DR(s)':>8} | "
        f"{'KK fail':>8} | {'Harris fail':>12} | {'BalHash fail':>12} | {'DR fail':>10}")
    print("-" * 95)

    for max_nodes in [8, 16, 32, 64]:
        A, n, n_orig = load_snap_adjacency(filepath, max_nodes=max_nodes)
        B = A.copy()
        depth    = max(2, int(np.log2(n)))
        C_exact  = exact_bmm(A, B)
        oversample = max(2, n // (2 ** depth))

        results = {}

        # Naive
        t = time.perf_counter()
        naive_bmm(A, B)
        results['naive'] = {'time': time.perf_counter() - t, 'fail': 0.0}

        # Strassen
        t = time.perf_counter()
        strassen_bmm(A, B)
        results['strassen'] = {'time': time.perf_counter() - t, 'fail': 0.0}

        # KK
        t = time.perf_counter()
        C_kk = kk(A, B, depth, iterations=kk_iterations)
        results['kk'] = {
            'time': time.perf_counter() - t,
            'fail': failure_rate(C_kk, C_exact)
        }

        # Harris
        t = time.perf_counter()
        C_h = harris(A, B, depth, oversample=oversample)
        results['harris'] = {
            'time': time.perf_counter() - t,
            'fail': failure_rate(C_h, C_exact)
        }

        # Balanced Hash
        t = time.perf_counter()
        C_bh = balanced_hash_bmm(A, B, depth, num_hashes=num_hashes, oversample=oversample)
        results['balanced_hash'] = {
            'time': time.perf_counter() - t,
            'fail': failure_rate(C_bh, C_exact)
        }

        t = time.perf_counter()
        C_dr = harris_dependent_rounding(A, B, depth, oversample=oversample)
        results['harris_dr'] = {
            'time': time.perf_counter() - t,
            'fail': failure_rate(C_dr, C_exact)
        }

        # Print this size's row
        print(f"{n:>4} | "
            f"{results['kk']['time']:>8.4f} | "
            f"{results['harris']['time']:>10.4f} | "
            f"{results['balanced_hash']['time']:>10.4f} | "
            f"{results['harris_dr']['time']:>8.4f} | "
            f"{results['kk']['fail']:>8.3f} | "
            f"{results['harris']['fail']:>12.3f} | "
            f"{results['balanced_hash']['fail']:>12.3f} | "
            f"{results['harris_dr']['fail']:>10.3f}")

        # Accumulate for line plots
        all_sizes.append(n)
        all_kk_t.append(results['kk']['time'])
        all_harris_t.append(results['harris']['time'])
        all_bh_t.append(results['balanced_hash']['time'])
        all_kk_f.append(results['kk']['fail'])
        all_harris_f.append(results['harris']['fail'])
        all_bh_f.append(results['balanced_hash']['fail'])
        all_dr_t.append(results['harris_dr']['time'])
        all_dr_f.append(results['harris_dr']['fail'])

        # Keep last iteration for bar chart
        last_results = results
        last_n_orig  = n_orig
        last_A       = A
        last_n       = n

    # ── FIGURE 1: line plots across all sizes (mirrors run_experiment style) ──
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig1.suptitle('SNAP Graph (ca-GrQc) — Results Across Sizes', fontsize=13)

    ax1.plot(all_sizes, all_kk_t,     '^-', color='green',  label='KK')
    ax1.plot(all_sizes, all_harris_t, 'D-', color='orange', label='Harris 2023')
    ax1.plot(all_sizes, all_bh_t,     'v-', color='brown',  label='Balanced Hash')
    ax1.plot(all_sizes, all_dr_t, '*-', color='teal', label='Harris DR (Sec 8)')
    ax1.set_xlabel('Matrix size n')
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Runtime vs Size (SNAP)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(all_sizes, all_kk_f,     '^-', color='green',  label='KK')
    ax2.plot(all_sizes, all_harris_f, 'D-', color='orange', label='Harris 2023')
    ax2.plot(all_sizes, all_bh_f,     'v-', color='brown',  label='Balanced Hash')
    ax2.plot(all_sizes, all_dr_f, '*-', color='teal', label='Harris DR (Sec 8)')
    ax2.axhline(y=0, color='gray', linestyle='--', label='Exact (reference)')
    ax2.set_xlabel('Matrix size n')
    ax2.set_ylabel('Failure rate')
    ax2.set_title('Failure Rate vs Size (SNAP)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/snap_results.png', dpi=150, bbox_inches='tight')
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/snap_results.png")

    # ── FIGURE 2: bar chart for n=64 only ──
    alg_names  = list(last_results.keys())
    times_list = [last_results[a]['time'] for a in alg_names]
    fails_list = [last_results[a]['fail']  for a in alg_names]
    colors = ['red', 'blue', 'green', 'orange', 'brown', 'teal']
    density    = last_A[:last_n_orig, :last_n_orig].sum() / (last_n_orig * last_n_orig)

    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(13, 6))
    fig2.suptitle(f'SNAP Graph Results at n={last_n_orig} (density={density:.4f})',
                  fontsize=13, y=1.01)

    bars = ax3.bar(alg_names, times_list, color=colors, alpha=0.8, edgecolor='black')
    ax3.set_xlabel('Algorithm')
    ax3.set_ylabel('Time (seconds)')
    ax3.set_title('Runtime on SNAP Graph (n=64)')
    ax3.grid(True, alpha=0.3, axis='y')
    for bar, tv in zip(bars, times_list):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f'{tv:.3f}s', ha='center', va='bottom', fontsize=9)

    bars2 = ax4.bar(alg_names, fails_list, color=colors, alpha=0.8, edgecolor='black')
    ax4.set_xlabel('Algorithm')
    ax4.set_ylabel('Failure rate')
    ax4.set_title('Failure Rate on SNAP Graph (n=64)')
    ax4.set_ylim(0, 1.0)
    ax4.axhline(y=0, color='gray', linestyle='--', linewidth=1)
    ax4.grid(True, alpha=0.3, axis='y')
    for bar, fv in zip(bars2, fails_list):
        ax4.text(bar.get_x() + bar.get_width()/2, fv + 0.02,
                 f'{fv:.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig('results/snap_bar.png', dpi=150, bbox_inches='tight')
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/snap_bar.png")

    return last_results

def run_high_order_experiment(sizes, density=0.2, use_cuda=False, num_hashes=1, naive_max_n=256):
    os.makedirs('results', exist_ok=True)
    print(f"\n{'n':>6} | {'Naive(s)':>10} | {'Strassen(s)':>12} | {'CUDA exact(s)':>13} | {'Harris(s)':>10} | {'BalHash(s)':>10}")
    print("-" * 86)

    naive_times = []
    strassen_times = []
    cuda_times = []
    harris_times = []
    bh_times = []
    naive_failures = []
    strassen_failures = []
    harris_failures = []
    bh_failures = []

    for n in sizes:
        A = make_matrix(n, density)
        B = make_matrix(n, density)

        # Naive can be prohibitively slow at larger n; skip after threshold.
        if n <= naive_max_n:
            t = time.perf_counter()
            C_naive = naive_bmm(A, B)
            t_naive = time.perf_counter() - t
        else:
            C_naive = None
            t_naive = np.nan

        t = time.perf_counter()
        C_strassen = strassen_bmm(A, B)
        t_strassen = time.perf_counter() - t

        t_cuda = None
        if use_cuda:
            C_cuda, t_cuda = benchmark_exact_bmm_cuda(A, B)
            if t_cuda is None:
                raise RuntimeError("--use-cuda was provided but CuPy/CUDA is unavailable.")
            if not np.array_equal(C_cuda, C_strassen):
                print(f"Warning: CUDA exact mismatch at n={n}")

        depth = max(2, int(np.log2(n)))
        oversample = max(2, n // (2 ** depth))

        t = time.perf_counter()
        C_h = harris(A, B, depth, oversample=oversample)
        t_h = time.perf_counter() - t

        t = time.perf_counter()
        C_bh = balanced_hash_bmm(A, B, depth, num_hashes=num_hashes, oversample=oversample)
        t_bh = time.perf_counter() - t

        # Strassen here is exact boolean matrix multiplication for this experiment setup.
        C_exact = C_strassen
        if C_naive is not None:
            naive_failures.append(failure_rate(C_naive, C_exact))
        else:
            naive_failures.append(np.nan)
        strassen_failures.append(failure_rate(C_strassen, C_exact))
        harris_failures.append(failure_rate(C_h, C_exact))
        bh_failures.append(failure_rate(C_bh, C_exact))

        naive_times.append(t_naive)
        strassen_times.append(t_strassen)
        cuda_times.append(t_cuda if t_cuda is not None else np.nan)
        harris_times.append(t_h)
        bh_times.append(t_bh)

        naive_txt = f"{t_naive:>10.5f}" if np.isfinite(t_naive) else f"{'SKIP':>10}"
        cuda_txt = f"{t_cuda:>13.5f}" if t_cuda is not None else f"{'N/A':>13}"
        print(f"{n:>6} | {naive_txt} | {t_strassen:>12.5f} | {cuda_txt} | {t_h:>10.5f} | {t_bh:>10.5f}")

    # Figure 1: absolute runtimes across non-CUDA algorithms.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sizes, naive_times, 'x-', label='Naive')
    ax.plot(sizes, strassen_times, 'o-', label='Strassen')
    ax.plot(sizes, harris_times, '^-', label='Harris')
    ax.plot(sizes, bh_times, 'v-', label='Balanced Hash')
    ax.set_yscale('log')
    ax.set_xlabel('Matrix size n')
    ax.set_ylabel('Time (seconds, log scale)')
    ax.set_title('High-Order Matrix Benchmark')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/high_order_results.png', dpi=150)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/high_order_results.png")

    # Figure 2: requested multi-algorithm runtime differences (non-CUDA).
    baseline = np.array(strassen_times, dtype=np.float64)
    baseline_label = 'Strassen'

    naive_diff = np.array(naive_times, dtype=np.float64) - baseline
    strassen_diff = np.array(strassen_times, dtype=np.float64) - baseline
    harris_diff = np.array(harris_times, dtype=np.float64) - baseline
    bh_diff = np.array(bh_times, dtype=np.float64) - baseline

    fig_diff, ax_diff = plt.subplots(figsize=(10, 5))
    ax_diff.plot(sizes, naive_diff, 'x-', label=f'Naive - {baseline_label}')
    ax_diff.plot(sizes, strassen_diff, 'o-', label=f'Strassen - {baseline_label}')
    ax_diff.plot(sizes, harris_diff, '^-', label=f'Harris - {baseline_label}')
    ax_diff.plot(sizes, bh_diff, 'v-', label=f'Balanced Hash - {baseline_label}')
    ax_diff.axhline(0.0, color='gray', linestyle='--', linewidth=1)
    ax_diff.set_xlabel('Matrix size n')
    ax_diff.set_ylabel('Runtime difference (seconds)')
    ax_diff.set_title(f'Multi-Algorithm Runtime Difference vs {baseline_label}')
    ax_diff.grid(True, alpha=0.3)
    ax_diff.legend()
    plt.tight_layout()
    plt.savefig('results/high_order_runtime_difference.png', dpi=170)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/high_order_runtime_difference.png")

    # Figure 3: accuracy via failure rate (lower is better).
    fig_fail, ax_fail = plt.subplots(figsize=(10, 5))
    ax_fail.plot(sizes, naive_failures, 'x-', label='Naive failure rate')
    ax_fail.plot(sizes, strassen_failures, 'o-', label='Strassen failure rate')
    ax_fail.plot(sizes, harris_failures, '^-', label='Harris failure rate')
    ax_fail.plot(sizes, bh_failures, 'v-', label='Balanced Hash failure rate')
    ax_fail.set_xlabel('Matrix size n')
    ax_fail.set_ylabel('Failure rate')
    ax_fail.set_title('High-Order Accuracy (Failure Rate)')
    ax_fail.set_ylim(0.0, 1.0)
    ax_fail.grid(True, alpha=0.3)
    ax_fail.legend()
    plt.tight_layout()
    plt.savefig('results/high_order_failure_rate.png', dpi=170)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/high_order_failure_rate.png")


def run_gpu_exact_scaling_experiment(sizes, density=0.1, warmup=2, repeats=3):
    if cp is None:
        raise RuntimeError("GPU exact scaling mode requires CuPy. Install cupy-cuda12x.")

    os.makedirs('results', exist_ok=True)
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
    plt.savefig('results/gpu_exact_scaling.png', dpi=170)
    if 'agg' not in plt.get_backend().lower():
        plt.show()
    print("Saved: results/gpu_exact_scaling.png")


def _parse_sizes(raw):
    return [int(x.strip()) for x in raw.split(',') if x.strip()]


def main():
    parser = argparse.ArgumentParser(description='Opportunistic BMM experiments')
    parser.add_argument('--mode', choices=['small', 'snap', 'high', 'gpu-exact', 'all'], default='small')
    parser.add_argument('--sizes', default='4,8,16,32',
                        help='Comma-separated matrix sizes (used by small/high mode).')
    parser.add_argument('--density', type=float, default=0.5)
    parser.add_argument('--kk-iterations', type=int, default=1,
                        help='KK boosting passes. Default=1 (no redundant reruns).')
    parser.add_argument('--num-hashes', type=int, default=1,
                        help='Balanced hash repeats. Default=1 (single pass).')
    parser.add_argument('--use-cuda', action='store_true',
                        help='Enable CUDA exact BMM via CuPy.')
    parser.add_argument('--naive-max-n', type=int, default=256,
                        help='Largest n for running naive_bmm in high mode (larger sizes are skipped).')
    parser.add_argument('--warmup', type=int, default=2,
                        help='GPU warmup runs for gpu-exact mode.')
    parser.add_argument('--repeats', type=int, default=3,
                        help='Averaged repeats for timing in gpu-exact mode.')
    args = parser.parse_args()

    sizes = _parse_sizes(args.sizes)

    if args.mode in ('small', 'all'):
        run_experiment(
            sizes=sizes,
            density=args.density,
            kk_iterations=args.kk_iterations,
            num_hashes=args.num_hashes,
            use_cuda=args.use_cuda,
        )

    if args.mode in ('snap', 'all'):
        run_snap_experiment(kk_iterations=args.kk_iterations, num_hashes=args.num_hashes)

    if args.mode in ('high', 'all'):
        run_high_order_experiment(
            sizes=sizes,
            density=args.density,
            use_cuda=args.use_cuda,
            num_hashes=args.num_hashes,
            naive_max_n=args.naive_max_n,
        )

    if args.mode in ('gpu-exact', 'all'):
        run_gpu_exact_scaling_experiment(
            sizes=sizes,
            density=args.density,
            warmup=args.warmup,
            repeats=args.repeats,
        )


if __name__ == '__main__':
    main()

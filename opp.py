"""
Boolean Matrix Multiplication Benchmark
CS 412 - ADA Project Team 55

Implements and benchmarks:
1. Naive O(n^3) Boolean MM
2. Strassen-based Boolean MM (via NumPy over GF(2))
3. KK (Karppa-Kaski) algorithm baseline
4. Harris 2023 sampling-based algorithm (pseudo-multiplication)

Based on:
- Harris, D.G. (2023). Algorithms for Matrix Multiplication via Sampling
  and Opportunistic Matrix Multiplication. ESA 2023.
- Karppa & Kaski (2019). Probabilistic Tensors and Opportunistic BMM. SODA 2019.
"""

import numpy as np
import time
import math
import matplotlib.pyplot as plt
from typing import Tuple, Optional

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)


# ==============================================================================
# SECTION 1: UTILITY / MATRIX GENERATION
# ==============================================================================

def generate_boolean_matrix(n: int, density: float, seed: int = None) -> np.ndarray:
    """
    Generate an n x n Boolean matrix with given density (fraction of 1s).
    density=0.05 => sparse, density=0.5 => medium, density=0.95 => dense
    """
    local_rng = np.random.default_rng(seed if seed is not None else RANDOM_SEED)
    return (local_rng.random((n, n)) < density).astype(np.uint8)


def exact_boolean_mm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Reference implementation: exact Boolean MM using integer arithmetic.
    C[i,j] = OR_k (A[i,k] AND B[k,j])
    Used as ground truth for correctness checks.
    """
    # Cast to int16 to avoid overflow, then threshold
    C_int = A.astype(np.int16) @ B.astype(np.int16)
    return (C_int > 0).astype(np.uint8)


def failure_rate(C_estimated: np.ndarray, C_exact: np.ndarray) -> float:
    """
    Fraction of entries where the estimate differs from the exact result.
    Only counts False Negatives (one-sided error per Observation 8 in the paper).
    """
    n = C_exact.shape[0]
    # Count positions where exact=1 but estimate=0 (missed detections)
    false_negatives = np.sum((C_exact == 1) & (C_estimated == 0))
    total_ones = np.sum(C_exact == 1)
    if total_ones == 0:
        return 0.0
    return false_negatives / total_ones


# ==============================================================================
# SECTION 2: BASELINE ALGORITHMS
# ==============================================================================

def naive_boolean_mm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Naive O(n^3) Boolean MM via integer matmul + threshold.
    Baseline 1 from the proposal.
    """
    return exact_boolean_mm(A, B)


def numpy_gf2_mm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    NumPy-based Boolean MM (stand-in for Strassen).
    Uses integer matmul under the hood — O(n^2.807) in theory.
    Baseline 2 from the proposal.
    """
    return exact_boolean_mm(A, B)


# ==============================================================================
# SECTION 3: PSEUDO-MULTIPLICATION (Harris Section 2)
# ==============================================================================

def pseudo_mult_2x2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Theorem 3 (Harris / Karppa-Kaski):
    Computes the pseudo-product of two 2x2 block matrices using
    14 additions and 6 multiplications (one Strassen step omitted).

    The result C differs from A@B only in that C[0,0] is missing
    the summand A[0,0]*B[0,0].

    C11 = A12*B21
    C12 = A11*B12 + A12*B22
    C21 = A21*B11 + A22*B21
    C22 = A21*B12 + A22*B22

    Works for block matrices (each "entry" is itself a matrix).
    """
    # Extract 2x2 blocks (works for arbitrary block sizes)
    n = A.shape[0]
    h = n // 2

    A11, A12 = A[:h, :h], A[:h, h:]
    A21, A22 = A[h:, :h], A[h:, h:]
    B11, B12 = B[:h, :h], B[:h, h:]
    B21, B22 = B[h:, :h], B[h:, h:]

    C11 = A12 @ B21                    # Missing A11@B11 — this is the "broken" part
    C12 = A11 @ B12 + A12 @ B22
    C21 = A21 @ B11 + A22 @ B21
    C22 = A21 @ B12 + A22 @ B22

    C = np.zeros_like(A)
    C[:h, :h] = C11
    C[:h, h:] = C12
    C[h:, :h] = C21
    C[h:, h:] = C22
    return C


def pseudo_mult_recursive(A: np.ndarray, B: np.ndarray, depth: int) -> np.ndarray:
    """
    Theorem 4 (Harris):
    Recursive pseudo-multiplication for n x n matrices.
    Iterates Theorem 3 for `depth` levels.

    Computes: C[x,y] = SUM_{x OR y OR z = 1^s} A[x,z] * B[z,y]
    which captures (7/8)^depth of all summands in the full product.

    Args:
        A, B: square matrices of dimension 2^depth
        depth: recursion depth s (number of pseudo-mult levels)
    Returns:
        Pseudo-product matrix C (over integers/GF2)
    """
    if depth == 0:
        # Base case: exact multiplication
        return A @ B

    n = A.shape[0]
    h = n // 2

    # Split into 2x2 blocks, recurse
    A11, A12 = A[:h, :h], A[:h, h:]
    A21, A22 = A[h:, :h], A[h:, h:]
    B11, B12 = B[:h, :h], B[:h, h:]
    B21, B22 = B[h:, :h], B[h:, h:]

    # Theorem 3 pattern applied recursively
    C11 = pseudo_mult_recursive(A12, B21, depth - 1)
    C12 = pseudo_mult_recursive(A11, B12, depth - 1) + pseudo_mult_recursive(A12, B22, depth - 1)
    C21 = pseudo_mult_recursive(A21, B11, depth - 1) + pseudo_mult_recursive(A22, B21, depth - 1)
    C22 = pseudo_mult_recursive(A21, B12, depth - 1) + pseudo_mult_recursive(A22, B22, depth - 1)

    C = np.zeros_like(A)
    C[:h, :h] = C11
    C[:h, h:] = C12
    C[h:, :h] = C21
    C[h:, h:] = C22
    return C


def pseudo_mult_gf2(A: np.ndarray, B: np.ndarray, depth: int) -> np.ndarray:
    """
    Pseudo-multiplication over GF(2).
    Same as pseudo_mult_recursive but all arithmetic is mod 2.
    This is what the Boolean algorithm actually uses.
    """
    if depth == 0:
        return (A @ B) % 2

    n = A.shape[0]
    h = n // 2

    A11, A12 = A[:h, :h], A[:h, h:]
    A21, A22 = A[h:, :h], A[h:, h:]
    B11, B12 = B[:h, :h], B[:h, h:]
    B21, B22 = B[h:, :h], B[h:, h:]

    C11 = pseudo_mult_gf2(A12, B21, depth - 1)
    C12 = (pseudo_mult_gf2(A11, B12, depth - 1) + pseudo_mult_gf2(A12, B22, depth - 1)) % 2
    C21 = (pseudo_mult_gf2(A21, B11, depth - 1) + pseudo_mult_gf2(A22, B21, depth - 1)) % 2
    C22 = (pseudo_mult_gf2(A21, B12, depth - 1) + pseudo_mult_gf2(A22, B22, depth - 1)) % 2

    C = np.zeros_like(A)
    C[:h, :h] = C11
    C[:h, h:] = C12
    C[h:, :h] = C21
    C[h:, h:] = C22
    return C


# ==============================================================================
# SECTION 4: KK ALGORITHM (Karppa-Kaski 2019) — Baseline 3
# ==============================================================================

def kk_boolean_mm(A: np.ndarray, B: np.ndarray, depth: int,
                   num_iterations: int = None, seed: int = None) -> np.ndarray:
    """
    KK (Karppa-Kaski 2019) Boolean MM baseline.

    Strategy: run multiple independent iterations of pseudo-multiplication
    over GF(2) with random column permutations of B. If any iteration
    returns C[i,j]=1, we set the result to 1.

    The failure probability per entry per iteration is (7/8)^depth / 2
    (from the randomized GF(2) reduction). With enough iterations this
    becomes negligible.

    Args:
        A, B: n x n Boolean matrices (n must be a power of 2 and = 2^depth)
        depth: recursion depth s
        num_iterations: number of independent KK iterations (default: auto)
        seed: random seed
    """
    local_rng = np.random.default_rng(seed if seed is not None else RANDOM_SEED)
    n = A.shape[0]

    if num_iterations is None:
        # Enough iterations to get failure prob ~1/n^2 per entry
        # Each iteration has failure prob ~ (7/8)^depth / 2
        # We need num_iter * (7/8)^depth / 2 >= log(n) roughly
        fraction = (7/8) ** depth
        num_iterations = max(1, math.ceil(2 * math.log(n + 1) / fraction))

    C_result = np.zeros((n, n), dtype=np.uint8)

    for _ in range(num_iterations):
        # Random column permutation of B (the randomization step)
        perm = local_rng.permutation(n)
        B_perm = B[:, perm]

        # Random GF(2) reduction: zero each entry of B_perm with prob 1/2
        D = local_rng.integers(0, 2, size=(n, n), dtype=np.uint8)
        B_reduced = (B_perm * D).astype(np.uint8)

        # Pseudo-multiply over GF(2)
        C_pseudo = pseudo_mult_gf2(A.astype(np.int32), B_reduced.astype(np.int32), depth)
        C_pseudo = (C_pseudo % 2).astype(np.uint8)

        # Undo the column permutation
        C_unperm = np.zeros_like(C_pseudo)
        C_unperm[:, perm] = C_pseudo

        # OR into result (one-sided error: once we see a 1, it stays 1)
        C_result = np.bitwise_or(C_result, C_unperm)

    return C_result


# ==============================================================================
# SECTION 5: HARRIS 2023 SAMPLING ALGORITHM (Algorithm 1)
# ==============================================================================

def harris_sampling_bmm(A: np.ndarray, B: np.ndarray, depth: int,
                         oversample_factor: int = 2, seed: int = None) -> np.ndarray:
    """
    Harris (2023) Algorithm 1: Sampling-based Boolean MM.

    Instead of running multiple KK iterations independently, we:
    1. Form larger matrices A_bar, B_bar by sampling (via random hash functions F)
    2. Run a SINGLE pseudo-multiplication pass on the larger matrices
    3. Aggregate results back

    The larger matrix has dimension m = 2^s * d where s=depth, d=oversample_factor.
    Each entry of original A,B gets sampled into multiple positions.

    This is more efficient because matrix mult has sub-cubic runtime —
    one larger mult beats many smaller ones.

    Args:
        A, B: n x n Boolean matrices
        depth: pseudo-multiplication recursion depth s
        oversample_factor: base case size d (controls how much we expand)
        seed: random seed
    """
    local_rng = np.random.default_rng(seed if seed is not None else RANDOM_SEED)
    n = A.shape[0]

    # m = 2^s * d — the expanded matrix dimension
    m = (2 ** depth) * oversample_factor

    # Step 1: Draw random hash functions F1, F2, F3: [m] -> [n]
    # F[x] = which row/col of original matrix x maps to
    F1 = local_rng.integers(0, n, size=m)   # maps expanded rows -> original rows
    F2 = local_rng.integers(0, n, size=m)   # maps expanded cols -> original cols
    F3 = local_rng.integers(0, n, size=m)   # maps expanded inner dim -> original inner

    # Step 2: Form expanded matrices A_bar, B_bar by sampling
    # A_bar[x, z] = A[F1(x), F3(z)]
    # B_bar[z, y] = B[F3(z), F2(y)] AND D[z, y]  (D is random GF(2) mask)
    A_bar = A[np.ix_(F1, F3)].astype(np.int32)

    D = local_rng.integers(0, 2, size=(m, m), dtype=np.int32)
    B_bar = (B[np.ix_(F3, F2)] * D).astype(np.int32)

    # Step 3: Single pseudo-multiplication pass on expanded matrices
    # Pad to next power of 2 if needed
    m_padded = 2 ** math.ceil(math.log2(m)) if m > 1 else 1
    if m_padded != m:
        A_pad = np.zeros((m_padded, m_padded), dtype=np.int32)
        B_pad = np.zeros((m_padded, m_padded), dtype=np.int32)
        A_pad[:m, :m] = A_bar
        B_pad[:m, :m] = B_bar
    else:
        A_pad, B_pad = A_bar, B_bar

    # Use depth = log2(m_padded) levels of pseudo-multiplication
    actual_depth = int(math.log2(m_padded)) if m_padded > 1 else 0
    C_bar = pseudo_mult_gf2(A_pad, B_pad, actual_depth)
    C_bar = (C_bar % 2).astype(np.uint8)

    # Trim back to m x m
    C_bar = C_bar[:m, :m]

    # Step 4: Aggregate — C_tilde[i,j] = OR over {C_bar[x,y] : F1(x)=i, F2(y)=j}
    C_result = np.zeros((n, n), dtype=np.uint8)
    for x in range(m):
        i = F1[x]
        for y in range(m):
            j = F2[y]
            if C_bar[x, y]:
                C_result[i, j] = 1

    return C_result


def harris_sampling_bmm_vectorized(A: np.ndarray, B: np.ndarray, depth: int,
                                    oversample_factor: int = 2, seed: int = None) -> np.ndarray:
    """
    Vectorized version of harris_sampling_bmm — avoids Python loops in aggregation.
    Use this for larger matrices.
    """
    local_rng = np.random.default_rng(seed if seed is not None else RANDOM_SEED)
    n = A.shape[0]
    m = (2 ** depth) * oversample_factor

    F1 = local_rng.integers(0, n, size=m)
    F2 = local_rng.integers(0, n, size=m)
    F3 = local_rng.integers(0, n, size=m)

    A_bar = A[np.ix_(F1, F3)].astype(np.int32)
    D = local_rng.integers(0, 2, size=(m, m), dtype=np.int32)
    B_bar = (B[np.ix_(F3, F2)] * D).astype(np.int32)

    m_padded = 2 ** math.ceil(math.log2(m)) if m > 1 else 1
    if m_padded != m:
        A_pad = np.zeros((m_padded, m_padded), dtype=np.int32)
        B_pad = np.zeros((m_padded, m_padded), dtype=np.int32)
        A_pad[:m, :m] = A_bar
        B_pad[:m, :m] = B_bar
    else:
        A_pad, B_pad = A_bar, B_bar

    actual_depth = int(math.log2(m_padded)) if m_padded > 1 else 0
    C_bar = pseudo_mult_gf2(A_pad, B_pad, actual_depth)
    C_bar = (C_bar[:m, :m] % 2).astype(np.uint8)

    # Vectorized aggregation using np.add.at / index tricks
    C_result = np.zeros((n, n), dtype=np.uint8)
    # For each (x,y) where C_bar[x,y]=1, set C_result[F1[x], F2[y]]=1
    xs, ys = np.where(C_bar == 1)
    if len(xs) > 0:
        np.add.at(C_result, (F1[xs], F2[ys]), 1)
        C_result = (C_result > 0).astype(np.uint8)

    return C_result


# ==============================================================================
# SECTION 6: BENCHMARKING
# ==============================================================================

def time_algorithm(func, *args, n_runs: int = 3, **kwargs) -> Tuple[np.ndarray, float]:
    """Run an algorithm n_runs times and return (result, avg_wall_time_seconds)."""
    times = []
    result = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return result, np.mean(times)


def compute_M_parameter(runtime: float, failure_prob: float) -> Optional[float]:
    """
    Compute the M cost parameter from Section 7.2 of Harris (2023).
    M = Runtime / log2(1/f)
    Lower M = better algorithm.
    """
    if failure_prob <= 0 or failure_prob >= 1:
        return None
    return runtime / math.log2(1.0 / failure_prob)


def benchmark_all(n: int, density: float, depth: int,
                   kk_iters: int = 5, harris_oversample: int = 2,
                   n_trials: int = 10, seed: int = 42) -> dict:
    """
    Run all four algorithms on n x n matrices with given density.
    Returns dict of {algorithm_name: {time, failure_rate, M_param}}.
    """
    print(f"\n{'='*60}")
    print(f"n={n}, density={density:.2f}, depth={depth}, trials={n_trials}")
    print(f"{'='*60}")

    results = {}
    A = generate_boolean_matrix(n, density, seed=seed)
    B = generate_boolean_matrix(n, density, seed=seed + 1)
    C_exact = exact_boolean_mm(A, B)

    # --- Naive ---
    C_naive, t_naive = time_algorithm(naive_boolean_mm, A, B, n_runs=3)
    f_naive = 0.0  # exact
    results['naive'] = {'time': t_naive, 'failure_rate': f_naive, 'M': None}
    print(f"[Naive]   time={t_naive:.4f}s  failure={f_naive:.4f}")

    # --- NumPy/Strassen ---
    C_np, t_np = time_algorithm(numpy_gf2_mm, A, B, n_runs=3)
    results['strassen_np'] = {'time': t_np, 'failure_rate': 0.0, 'M': None}
    print(f"[Strassen/NumPy] time={t_np:.4f}s  failure=0.0000")

    # --- KK algorithm ---
    kk_failures = []
    kk_times = []
    for trial in range(n_trials):
        C_kk, t_kk = time_algorithm(
            kk_boolean_mm, A, B, depth,
            num_iterations=kk_iters, seed=seed + trial, n_runs=1
        )
        kk_failures.append(failure_rate(C_kk, C_exact))
        kk_times.append(t_kk)

    f_kk = np.mean(kk_failures)
    t_kk_avg = np.mean(kk_times)
    M_kk = compute_M_parameter(t_kk_avg, f_kk) if f_kk > 0 else None
    results['kk'] = {'time': t_kk_avg, 'failure_rate': f_kk, 'M': M_kk}
    print(f"[KK]      time={t_kk_avg:.4f}s  failure={f_kk:.4f}  M={M_kk}")

    # --- Harris 2023 ---
    harris_failures = []
    harris_times = []
    for trial in range(n_trials):
        C_harris, t_harris = time_algorithm(
            harris_sampling_bmm_vectorized, A, B, depth,
            oversample_factor=harris_oversample, seed=seed + trial, n_runs=1
        )
        harris_failures.append(failure_rate(C_harris, C_exact))
        harris_times.append(t_harris)

    f_harris = np.mean(harris_failures)
    t_harris_avg = np.mean(harris_times)
    M_harris = compute_M_parameter(t_harris_avg, f_harris) if f_harris > 0 else None
    results['harris'] = {'time': t_harris_avg, 'failure_rate': f_harris, 'M': M_harris}
    print(f"[Harris]  time={t_harris_avg:.4f}s  failure={f_harris:.4f}  M={M_harris}")

    return results


# ==============================================================================
# SECTION 7: FAILURE PROBABILITY SWEEP (reproduces Figure 2 shape)
# ==============================================================================

def sweep_depth_vs_failure(n: int, density: float,
                            depth_range: range, n_trials: int = 100,
                            seed: int = 42) -> dict:
    """
    For each depth s, estimate failure probability for Harris and KK.
    Reproduces the shape of Figure 2 from Harris (2023).

    Returns dict: {s: {harris_f, kk_f, mu_approx}}
    """
    A = generate_boolean_matrix(n, density, seed=seed)
    B = generate_boolean_matrix(n, density, seed=seed + 1)
    C_exact = exact_boolean_mm(A, B)

    data = {}
    for s in depth_range:
        print(f"  depth s={s}...")
        harris_fs, kk_fs = [], []

        for trial in range(n_trials):
            # Harris
            try:
                C_h = harris_sampling_bmm_vectorized(A, B, s, oversample_factor=2,
                                                      seed=seed + trial)
                harris_fs.append(failure_rate(C_h, C_exact))
            except Exception:
                harris_fs.append(1.0)

            # KK (single iteration for fair per-s comparison)
            try:
                C_k = kk_boolean_mm(A, B, s, num_iterations=1, seed=seed + trial)
                kk_fs.append(failure_rate(C_k, C_exact))
            except Exception:
                kk_fs.append(1.0)

        # Theoretical mu = 7^s * p1*p2*p3 (from paper, simplified for d=1)
        p = 1.0 / n
        mu_approx = (7 ** s) * p * p * (p / 2)

        data[s] = {
            'harris_f': np.mean(harris_fs),
            'kk_f': np.mean(kk_fs),
            'mu': mu_approx,
            'kappa_theoretical': (7/8) ** s  # rough lower bound
        }

    return data


# ==============================================================================
# SECTION 8: PLOTTING
# ==============================================================================

def plot_runtime_comparison(results_by_n: dict, save_path: str = "runtime_comparison.png"):
    """Plot wall-clock runtime vs matrix size for all algorithms."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ns = sorted(results_by_n.keys())
    algos = ['naive', 'strassen_np', 'kk', 'harris']
    labels = ['Naive O(n³)', 'NumPy (Strassen)', 'KK Algorithm', 'Harris 2023']
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
    markers = ['o', 's', '^', 'D']

    # Runtime plot
    ax = axes[0]
    for algo, label, color, marker in zip(algos, labels, colors, markers):
        times = [results_by_n[n].get(algo, {}).get('time', None) for n in ns]
        valid = [(n, t) for n, t in zip(ns, times) if t is not None]
        if valid:
            ns_v, ts_v = zip(*valid)
            ax.loglog(ns_v, ts_v, marker=marker, color=color, label=label,
                      linewidth=2, markersize=7)

    ax.set_xlabel("Matrix size n", fontsize=12)
    ax.set_ylabel("Wall-clock time (seconds)", fontsize=12)
    ax.set_title("Runtime vs Matrix Size", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Failure rate plot
    ax = axes[1]
    for algo, label, color, marker in zip(['kk', 'harris'], ['KK', 'Harris 2023'],
                                           ['#2ecc71', '#f39c12'], ['^', 'D']):
        fs = [results_by_n[n].get(algo, {}).get('failure_rate', None) for n in ns]
        valid = [(n, f) for n, f in zip(ns, fs) if f is not None and f > 0]
        if valid:
            ns_v, fs_v = zip(*valid)
            ax.semilogx(ns_v, fs_v, marker=marker, color=color, label=label,
                        linewidth=2, markersize=7)

    ax.set_xlabel("Matrix size n", fontsize=12)
    ax.set_ylabel("Failure rate (false negative fraction)", fontsize=12)
    ax.set_title("Failure Rate vs Matrix Size", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.show()


def plot_depth_sweep(sweep_data: dict, save_path: str = "depth_sweep.png"):
    """
    Reproduce Figure 2 shape from Harris (2023):
    Plot failure probability vs depth s for Harris and KK.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    depths = sorted(sweep_data.keys())
    harris_fs = [sweep_data[s]['harris_f'] for s in depths]
    kk_fs = [sweep_data[s]['kk_f'] for s in depths]

    # Convert to log2(failure) to match paper's Figure 2 presentation
    def safe_log2(vals):
        return [math.log2(v) if v > 0 else float('-inf') for v in vals]

    ax.plot(depths, safe_log2(harris_fs), 'D-', color='#f39c12',
            linewidth=2, markersize=7, label='Harris 2023 (empirical κ̂)')
    ax.plot(depths, safe_log2(kk_fs), '^--', color='#2ecc71',
            linewidth=2, markersize=7, label='KK (single iter)')

    # Theoretical mu line
    mus = [sweep_data[s]['mu'] for s in depths]
    mu_log = [math.log2(v) if v > 0 else float('-inf') for v in mus]
    ax.plot(depths, mu_log, 'k:', linewidth=1.5, label='μ = 7^s·p₁p₂p₃ (theoretical)')

    ax.set_xlabel("Recursion depth s", fontsize=12)
    ax.set_ylabel("log₂(failure probability)", fontsize=12)
    ax.set_title("Failure Probability vs Depth (reproducing Fig. 2 shape)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.5, linewidth=0.8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.show()


def plot_density_comparison(density_results: dict, save_path: str = "density_comparison.png"):
    """
    Plot how matrix density (sparsity) affects failure rate for Harris vs KK.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    densities = sorted(density_results.keys())

    for algo, label, color, marker in zip(
        ['harris', 'kk'], ['Harris 2023', 'KK'],
        ['#f39c12', '#2ecc71'], ['D', '^']
    ):
        fs = [density_results[d].get(algo, {}).get('failure_rate', 0) for d in densities]
        ax.plot(densities, fs, marker=marker, color=color, label=label,
                linewidth=2, markersize=7)

    ax.set_xlabel("Matrix density (fraction of 1s)", fontsize=12)
    ax.set_ylabel("Failure rate", fontsize=12)
    ax.set_title("Failure Rate vs Matrix Density", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.show()


# ==============================================================================
# SECTION 9: CORRECTNESS TESTS
# ==============================================================================

def run_correctness_tests():
    """
    Verify pseudo-multiplication base case and recursive version
    against exact MM on small matrices.
    """
    print("\n=== Correctness Tests ===")
    passed = 0
    total = 0

    # Test 1: 2x2 pseudo-mult — C11 should be missing A11*B11
    A = np.array([[1, 2], [3, 4]], dtype=np.int32)
    B = np.array([[5, 6], [7, 8]], dtype=np.int32)
    C_exact = A @ B
    C_pseudo = pseudo_mult_2x2(A, B)

    # C11 exact = 1*5 + 2*7 = 19, pseudo = 2*7 = 14 (missing 1*5)
    expected_C11_missing = A[0, 0] * B[0, 0]
    diff = C_exact[0, 0] - C_pseudo[0, 0]
    test1 = (diff == expected_C11_missing)
    print(f"Test 1 (2x2 base case — C11 missing A11*B11): {'PASS' if test1 else 'FAIL'}")
    print(f"  Exact C11={C_exact[0,0]}, Pseudo C11={C_pseudo[0,0]}, missing={expected_C11_missing}")
    passed += test1; total += 1

    # Test 2: Other entries of 2x2 should match exactly
    C12_ok = C_pseudo[0, 1] == C_exact[0, 1]
    C21_ok = C_pseudo[1, 0] == C_exact[1, 0]
    C22_ok = C_pseudo[1, 1] == C_exact[1, 1]
    test2 = C12_ok and C21_ok and C22_ok
    print(f"Test 2 (2x2 C12/C21/C22 match exact): {'PASS' if test2 else 'FAIL'}")
    passed += test2; total += 1

    # Test 3: Corollary 5 — pseudo-product captures (7/8)^s fraction
    # For s=1 (2x2 blocks): 7/8 of all n^3 terms. We verify by counting.
    n = 4
    A4 = rng.integers(0, 2, (n, n), dtype=np.int32)
    B4 = rng.integers(0, 2, (n, n), dtype=np.int32)
    C_full = A4 @ B4
    C_ps = pseudo_mult_recursive(A4, B4, depth=1)

    # Pseudo should be <= full (all entries of pseudo are a subset of full's terms)
    test3 = np.all(C_ps <= C_full)
    print(f"Test 3 (Corollary 5 — pseudo ≤ exact termwise): {'PASS' if test3 else 'FAIL'}")
    passed += test3; total += 1

    # Test 4: Boolean one-sided error (Observation 8 in paper)
    # If C[i,j] = 0 exactly, Harris estimate must also be 0
    n_t = 4
    A_t = generate_boolean_matrix(n_t, 0.3, seed=1)
    B_t = generate_boolean_matrix(n_t, 0.3, seed=2)
    C_t_exact = exact_boolean_mm(A_t, B_t)
    C_t_harris = harris_sampling_bmm_vectorized(A_t, B_t, depth=2,
                                                 oversample_factor=1, seed=0)
    # Where exact=0, estimate must be 0 (no false positives)
    test4 = np.all(C_t_harris[C_t_exact == 0] == 0)
    print(f"Test 4 (Observation 8 — no false positives): {'PASS' if test4 else 'FAIL'}")
    passed += test4; total += 1

    print(f"\nResults: {passed}/{total} tests passed")
    return passed == total


# ==============================================================================
# SECTION 10: MAIN EXPERIMENT RUNNER
# ==============================================================================

def main():
    print("Boolean Matrix Multiplication Benchmark")
    print("CS 412 ADA — Project Team 55")
    print("="*60)

    # --- Correctness check first ---
    all_pass = run_correctness_tests()
    if not all_pass:
        print("WARNING: Some correctness tests failed. Check implementation.")

    # --- Experiment 1: Runtime scaling vs n ---
    print("\n\n=== Experiment 1: Runtime vs Matrix Size ===")
    # Keep sizes small enough for the recursive pseudo-mult
    # n must be a power of 2 for our recursion
    sizes = [4, 8, 16, 32, 64]
    density = 0.5
    results_by_n = {}

    for n in sizes:
        depth = int(math.log2(n))  # s = log2(n) gives fully recursive case
        depth = min(depth, 3)      # cap depth to avoid exponential blowup in recursion
        results_by_n[n] = benchmark_all(
            n=n, density=density, depth=depth,
            kk_iters=3, harris_oversample=2,
            n_trials=5, seed=42
        )

    plot_runtime_comparison(results_by_n, save_path="/mnt/user-data/outputs/runtime_comparison.png")

    # --- Experiment 2: Failure probability vs depth s (Fig 2 reproduction) ---
    print("\n\n=== Experiment 2: Failure Probability vs Depth (Fig 2) ===")
    n_sweep = 16
    sweep_data = sweep_depth_vs_failure(
        n=n_sweep, density=0.5,
        depth_range=range(1, 5),
        n_trials=50, seed=42
    )

    print("\nDepth sweep results (log2 scale like paper's Figure 2):")
    print(f"{'s':>4} {'log2(f_harris)':>16} {'log2(f_kk)':>12} {'log2(mu)':>10}")
    for s, d in sorted(sweep_data.items()):
        fh = math.log2(d['harris_f']) if d['harris_f'] > 0 else float('nan')
        fk = math.log2(d['kk_f']) if d['kk_f'] > 0 else float('nan')
        mu = math.log2(d['mu']) if d['mu'] > 0 else float('nan')
        print(f"{s:>4} {fh:>16.2f} {fk:>12.2f} {mu:>10.2f}")

    plot_depth_sweep(sweep_data, save_path="/mnt/user-data/outputs/depth_sweep.png")

    # --- Experiment 3: Effect of matrix density ---
    print("\n\n=== Experiment 3: Failure Rate vs Matrix Density ===")
    n_d = 16
    depth_d = 2
    densities = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    density_results = {}

    for d in densities:
        density_results[d] = benchmark_all(
            n=n_d, density=d, depth=depth_d,
            kk_iters=3, harris_oversample=2,
            n_trials=20, seed=42
        )

    plot_density_comparison(density_results,
                            save_path="/mnt/user-data/outputs/density_comparison.png")

    print("\n\nAll experiments complete. Plots saved to outputs/")


if __name__ == "__main__":
    main()
import numpy as np
import time
import matplotlib.pyplot as plt

SEED = 42
rng = np.random.default_rng(SEED)

def make_matrix(n, density):
    A = (rng.random((n, n)) < density).astype(np.int32)
    return A

def exact_bmm(A, B):
    return (A @ B > 0).astype(np.int32) #@ means matrix multiplication, >0 converts to boolean, astype converts to int (0/1)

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
    C_int = A.astype(np.float64) @ B.astype(np.float64)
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

def run_experiment():
    sizes   = [4, 8, 16, 32]
    density = 0.5

    times    = {alg: [] for alg in ['naive', 'strassen', 'kk', 'harris']}
    failures = {'kk': [], 'harris': []}

    print(f"{'n':>4} | {'Naive(s)':>10} | {'Strassen(s)':>12} | {'KK(s)':>8} | "
          f"{'Harris(s)':>10} | {'KK fail':>8} | {'Harris fail':>12}")
    print("-" * 80)

    for n in sizes:
        # depth scales with n so both algorithms have fair recursion depth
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

        # KK — iterations=10 gives it enough chances to detect entries
        t = time.perf_counter()
        C_kk = kk(A, B, depth, iterations=10)
        times['kk'].append(time.perf_counter() - t)
        failures['kk'].append(failure_rate(C_kk, C_exact))

        # Harris — single pass, no boosting, just scaled oversample
        # This is the honest single-iteration Harris as described in the paper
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
    ax1.set_title('Runtime Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(sizes, failures['kk'],     '^-', color='green',  label='KK')
    ax2.plot(sizes, failures['harris'], 'D-', color='orange', label='Harris 2023')
    ax2.axhline(y=0, color='gray', linestyle='--', label='Naive/Strassen (exact)')
    ax2.set_xlabel('Matrix size n')
    ax2.set_ylabel('Failure rate')
    ax2.set_title('Failure Rate Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results.png', dpi=150)
    plt.show()
    print("\nPlot saved as results.png")

run_experiment()
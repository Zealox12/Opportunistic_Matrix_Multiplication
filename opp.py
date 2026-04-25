import numpy as np
import time
import matplotlib.pyplot as plt

SEED = 42
rng = np.random.default_rng(SEED)

WORD_BITS = 64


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

def run_experiment():
    sizes   = [4, 8, 16, 32]
    density = 0.5

    times    = {alg: [] for alg in ['naive', 'strassen', 'gf2_bitslice', 'gf2_m4rm', 'kk', 'harris', 'balanced_hash']}
    failures = {'kk': [], 'harris': [], 'balanced_hash': []}

    print(f"{'n':>4} | {'Naive(s)':>10} | {'Strassen(s)':>12} | {'Bitslice(s)':>12} | "
        f"{'M4RM(s)':>10} | {'KK(s)':>8} | {'Harris(s)':>10} | {'Balanced(s)':>10} | "
        f"{'KK fail':>8} | {'Harris fail':>12} | {'Balanced fail':>14}")
    print("-" * 165)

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

        # Balanced hash — three hash functions with majority voting
        t = time.perf_counter()
        C_bh = balanced_hash_bmm(A, B, depth, num_hashes=3, oversample=oversample)
        times['balanced_hash'].append(time.perf_counter() - t)
        failures['balanced_hash'].append(failure_rate(C_bh, C_exact))

        print(f"{n:>4} | "
              f"{times['naive'][-1]:>10.5f} | "
              f"{times['strassen'][-1]:>12.5f} | "
              f"{times['gf2_bitslice'][-1]:>12.5f} | "
              f"{times['gf2_m4rm'][-1]:>10.5f} | "
              f"{times['kk'][-1]:>8.5f} | "
              f"{times['harris'][-1]:>10.5f} | "
              f"{times['balanced_hash'][-1]:>10.5f} | "
              f"{failures['kk'][-1]:>8.3f} | "
              f"{failures['harris'][-1]:>12.3f} | "
              f"{failures['balanced_hash'][-1]:>14.3f}")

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
    ax1.set_xlabel('Matrix size n')
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Runtime Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(sizes, failures['kk'],     '^-', color='green',  label='KK')
    ax2.plot(sizes, failures['harris'], 'D-', color='orange', label='Harris 2023')
    ax2.plot(sizes, failures['balanced_hash'], 'v-', color='brown', label='Balanced Hash')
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

run_experiment()
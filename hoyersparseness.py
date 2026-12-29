import numpy as np


def hoyer_sparsity(z: np.ndarray) -> float:
    """Compute overflow-safe, scale-invariant Hoyer sparsity h(z) in [0, 1]."""
    z = np.asarray(z, dtype=np.float64)
    if not np.all(np.isfinite(z)):
        raise ValueError("Input vector contains NaN or infinite values.")
    n = z.size
    if n < 2:
        raise ValueError("Vector dimension n must be >= 2.")
    max_abs = float(np.max(np.abs(z)))
    if max_abs == 0.0:
        raise ValueError("Hoyer sparsity is undefined for the zero vector.")
    z_scaled = z / max_abs
    norm2 = float(np.linalg.norm(z_scaled, 2))
    norm1 = float(np.linalg.norm(z_scaled, 1))
    val = (np.sqrt(n) - norm1 / norm2) / (np.sqrt(n) - 1.0)
    return float(np.clip(val, 0.0, 1.0))


def _construct_unit_hoyer_on_support(m: int, r: float) -> np.ndarray:
    """
    Explicit maximizer u in R_+^m with ||u||_2 = 1 and sum(u) = r for 1 <= r <= sqrt(m)
    (Theorem 1, Step 2).
    """
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    disc = max(0.0, (m - 1.0) * (m - r * r))
    u1 = (r + np.sqrt(disc)) / m
    u_rest = max(0.0, (r - u1) / (m - 1.0))
    u = np.full(m, u_rest, dtype=np.float64)
    u[0] = u1
    return u


def project_hoyer(y: np.ndarray, s: float) -> np.ndarray:
    """
    Free-scale Euclidean projection of y in R^n \\ {0} onto {z : h(z) = s}.

    Uses normalized gaps g_j = (M - |y|_(j)) / M, cancellation-free n - r^2,
    Welford's centered sum of squares, and overflow-safe final scaling by M.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("Input y must be a 1D array.")
    n = y.size
    if n < 2:
        raise ValueError("Vector dimension n must be >= 2.")
    if not np.isfinite(s) or not (0.0 <= s <= 1.0):
        raise ValueError("Target Hoyer sparsity s must be finite and lie in [0, 1].")
    if not np.all(np.isfinite(y)):
        raise ValueError("Input vector y contains NaN or infinite values.")

    signs = np.where(y >= 0.0, 1.0, -1.0)
    abs_y = np.abs(y)
    M = float(np.max(abs_y))
    if M == 0.0:
        raise ValueError("Projection onto C_s is not attained for y = 0.")

    if s == 0.0:
        return signs * (float(np.mean(abs_y / M)) * M)
    if s == 1.0:
        z = np.zeros_like(y)
        idx = int(np.argmax(abs_y))
        z[idx] = y[idx]
        return z

    rn = float(np.sqrt(n))
    r = float(rn - s * (rn - 1.0))
    # Cancellation-free D = n - r^2 = (sqrt(n) - r)(sqrt(n) + r)
    D = float(s * (rn - 1.0) * (rn + r))

    order = np.argsort(abs_y)[::-1]
    a_sorted = abs_y[order]
    a_unit = a_sorted / M
    g = (M - a_sorted) / M  # M - a is exact for a >= M/2
    g[0] = 0.0

    # Top-tie multiplicity m = |{i : |y_i| == M}|
    m = int(np.sum(g == 0.0))

    # Case 1 (Theorem 1, Step 2): Top-tie plateau m >= r^2 (i.e. m - n + D >= 0)
    if (m - n) + D >= 0.0:
        u_top = _construct_unit_hoyer_on_support(m, r)
        u = np.zeros(n, dtype=np.float64)
        u[:m] = u_top
        return _restore(u, a_unit, order, signs, M)

    # Case 2 (Theorem 1, Step 3): Unique thresholded solution (m < r^2)
    mean = 0.0
    W = 0.0
    tau = 0.0
    k_star = n
    for k in range(1, n + 1):
        d = g[k - 1] - mean
        mean += d / k
        W += d * (g[k - 1] - mean)
        excess = (k - n) + D  # k - r^2 without cancellation
        if k <= m or excess <= 0.0:
            continue
        tau = mean + np.sqrt(r * r * W / (k * excess))
        if k == n or tau <= g[k]:
            k_star = k
            break

    u = np.zeros(n, dtype=np.float64)
    u[:k_star] = np.maximum(1.0 - g[:k_star] / tau, 0.0)
    u /= np.linalg.norm(u, 2)
    return _restore(u, a_unit, order, signs, M)


def _restore(u, a_unit, order, signs, M):
    """Rescale, undo the sort, restore signs; refuse unrepresentable results."""
    with np.errstate(over="ignore"):
        x_sorted = (float(np.dot(a_unit, u)) * u) * M
    if not np.all(np.isfinite(x_sorted)):
        raise OverflowError("Projection exceeds the float64 range.")
    x = np.empty_like(x_sorted)
    x[order] = x_sorted
    return signs * x


def _dual_certificate_gap(y: np.ndarray, s: float, z: np.ndarray) -> float:
    """
    Largest violation of the optimality conditions for z (0 < s < 1):
    sparsity, sign alignment, radius ||z|| = a^T u, and a^T u = min F(mu).
    """
    M = float(np.max(np.abs(y)))
    a, x = np.abs(y) / M, z / M
    n = y.size
    r = float(np.sqrt(n) - s * (np.sqrt(n) - 1.0))
    radius = float(np.linalg.norm(x))
    u = np.abs(x) / radius
    primal = float(np.dot(a, u))

    F = lambda mu: float(mu * r + np.linalg.norm(np.maximum(a - mu, 0.0)))
    lo, hi = -1.0, 1.0
    while F(lo) < F(lo / 2) and lo > -1e8:
        lo *= 2
    for _ in range(200):
        c, d = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if F(c) < F(d):
            hi = d
        else:
            lo = c
    best = min(F(lo), F(1.0))
    sign_err = float(np.max(np.maximum(-x * np.sign(y), 0.0)))
    return max(abs(best - primal), abs(radius - primal), sign_err,
               abs(float(u.sum()) - r))


if __name__ == "__main__":
    # 1. Standard worked examples
    y_test = np.array([1.0, 2.0, 3.0])
    z_05 = project_hoyer(y_test, 0.5)
    z_08 = project_hoyer(y_test, 0.8)
    assert abs(hoyer_sparsity(z_05) - 0.5) < 1e-12
    assert abs(hoyer_sparsity(z_08) - 0.8) < 1e-12
    assert np.allclose(z_05, [0.07421072, 1.63992428, 3.20563783], atol=1e-7)
    assert np.allclose(z_08, [0.0, 0.52204619, 3.23826355], atol=1e-7)

    # 2. Extreme conditioning, tiny s, huge float64 values, and tie-plateau tests
    stress_cases = [
        ("Tiny s=1e-16", np.array([1.0, 2.0]), 1e-16, 1e-14),
        ("Tiny s=1e-12", np.array([1.0, 2.0, 3.0]), 1e-12, 1e-12),
        ("Huge 1e308", np.array([1e308, 1.5e308, 1.7e308]), 0.05, 1e-12),
        ("Subnormal-near", np.array([1e-300, 1.5e-300, 1.7e-300]), 0.05, 1e-12),
        ("Near-tie", np.array([-1.1513584, 1.15136816]), 0.2754739, 1e-11),
        ("Offset 1e8", 1e8 + np.array([0.0, 1.0, 2.0, 3.0]), 0.5, 1e-11),
        ("Offset 1e12", 1e12 + np.array([0.0, 1.0, 2.0, 3.0]), 0.5, 1e-11),
        ("Uniform tie m=3", np.array([1.0, 1.0, 1.0]), 0.5, 1e-12),
        ("Partial tie m=3", np.array([5.0, 5.0, 5.0, 1.0]), 0.6, 1e-12),
        ("Zero-entry neg mu", np.array([1.0, 0.0]), 0.1, 1e-12),
        ("Boundary s=0", np.array([-2.0, 5.0, 1.0]), 0.0, 1e-14),
        ("Boundary s=1", np.array([-2.0, 5.0, 1.0]), 1.0, 1e-14),
    ]
    for label, vec, sp, tol_err in stress_cases:
        z_out = project_hoyer(vec, sp)
        assert np.all(np.isfinite(z_out)), f"{label} produced non-finite output"
        err = abs(hoyer_sparsity(z_out) - sp)
        assert err < tol_err, f"{label} failed sparsity: err={err}"
        print(f"{label:18s} -> h(z*)={hoyer_sparsity(z_out):.12f}, |err|={err:.2e}")

    # Value checks that sparsity-only tests miss
    assert np.allclose(project_hoyer(np.array([-2.0, 5.0, 1.0]), 0.0), [-8 / 3, 8 / 3, 8 / 3])
    bad = project_hoyer(y_test, 0.5)
    assert _dual_certificate_gap(y_test, 0.5, 10 * bad) > 1e-3
    assert _dual_certificate_gap(y_test, 0.5, -bad) > 1e-3

    # 3. Randomized feasibility + dual optimality certificate sweep
    rng = np.random.default_rng(42)
    for _ in range(1000):
        n_rand = int(rng.integers(2, 12))
        s_rand = float(rng.uniform(1e-3, 1.0 - 1e-3))
        vals = rng.normal(size=n_rand)
        if rng.random() < 0.3:
            m_ties = int(rng.integers(2, n_rand + 1))
            vals[:m_ties] = np.max(np.abs(vals))
            rng.shuffle(vals)
        z_out = project_hoyer(vals, s_rand)
        assert abs(hoyer_sparsity(z_out) - s_rand) < 1e-11
        assert _dual_certificate_gap(vals, s_rand, z_out) < 1e-10
    print("All feasibility and dual optimality assertions passed.")

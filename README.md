# Euclidean Projection onto the Hoyer Sparsity Level Set

A short, elementary mathematical proof and scale-normalized NumPy reference implementation for the free-scale Euclidean projection onto the Hoyer sparsity level set $`\mathcal{C}_s = \lbrace z \in \mathbb{R}^n \setminus \lbrace 0 \rbrace : h(z) = s \rbrace`$.

---

## Table of Contents

1. [Problem Formulation](#1-problem-formulation)
2. [Elementary Proof via Dual Upper Bound](#2-elementary-proof-via-dual-upper-bound)
3. [Gap-Based Quadratic Solver for the Threshold](#3-gap-based-quadratic-solver-for-the-threshold)
4. [Floating-Point Conditioning and Design Choices](#4-floating-point-conditioning-and-design-choices)
5. [Worked Numerical Verifications](#5-worked-numerical-verifications)
6. [Related Work](#6-related-work)
7. [Reference NumPy Implementation](#7-reference-numpy-implementation)

---

## 1. Problem Formulation

Let $`y \in \mathbb{R}^n \setminus \lbrace 0 \rbrace`$ with $`n \ge 2`$. For any nonzero vector $`z \in \mathbb{R}^n \setminus \lbrace 0 \rbrace`$, the **Hoyer sparsity measure** is defined as:

```math
h(z) = \frac{\sqrt{n} - \frac{\|z\|_1}{\|z\|_2}}{\sqrt{n} - 1} \in [0, 1]
```

* $`h(z) = 0`$ corresponds to uniform magnitude ($`|z_1| = \dots = |z_n| > 0`$, where $`\|z\|_1 / \|z\|_2 = \sqrt{n}`$).
* $`h(z) = 1`$ corresponds to a single nonzero coordinate ($`\|z\|_1 / \|z\|_2 = 1`$).

Given a target sparsity $`s \in [0, 1]`$, enforcing $`h(z) = s`$ is equivalent to constraining the $`\ell_1 / \ell_2`$ norm ratio to:

```math
\frac{\|z\|_1}{\|z\|_2} = r, \qquad r := \sqrt{n} - s(\sqrt{n} - 1) \in [1, \sqrt{n}]
```

Define the Hoyer level set $`\mathcal{C}_s := \lbrace z \in \mathbb{R}^n \setminus \lbrace 0 \rbrace : \|z\|_1 = r \|z\|_2 \rbrace`$. Note that $`\mathcal{C}_s`$ is non-convex for $`s \in (0, 1)`$ and is not closed because $`0 \notin \mathcal{C}_s`$. We seek the free-scale Euclidean projection:

```math
\Pi_{\mathcal{C}_s}(y) = \arg\min_{z \in \mathcal{C}_s} \frac{1}{2} \|z - y\|_2^2
```

---

## 2. Elementary Proof via Dual Upper Bound

Rather than invoking KKT multipliers, compactness arguments, or constraint qualifications, we obtain existence, uniqueness, and exact construction directly from a radial decomposition and a single Cauchy–Schwarz upper bound.

Let $`a := |y| \in \mathbb{R}_+^n \setminus \lbrace 0 \rbrace`$, $`M := \max_{1 \le i \le n} a_i > 0`$, $`T := \lbrace i : a_i = M \rbrace`$ be the set of maximum-magnitude indices, and $`m := |T| \in \lbrace 1, \dots, n \rbrace`$. Define the unit Hoyer sphere in the non-negative orthant:

```math
U := \lbrace u \in \mathbb{R}_+^n : \|u\|_2 = 1,\ \mathbf{1}^\top u = r \rbrace
```

For every $`\mu \le M`$, define $`q(\mu) := (a - \mu\mathbf{1})_+ = \max(a - \mu\mathbf{1}, 0)`$ and the dual upper bound function:

```math
F(\mu) := \mu r + \|(a - \mu\mathbf{1})_+\|_2
```

### Theorem 1 (Existence and Complete Characterization)

For every $`y \in \mathbb{R}^n \setminus \lbrace 0 \rbrace`$ and every $`s \in [0, 1]`$, a global minimizer $`z^* \in \mathcal{C}_s`$ of $`\frac{1}{2}\|z - y\|_2^2`$ exists, satisfies $`\mathrm{sign}(z_i^*) = \mathrm{sign}(y_i)`$ whenever both $`z_i^* \neq 0`$ and $`y_i \neq 0`$, and has magnitude $`|z^*| = t^* u^*`$ characterized by three exhaustive cases:

1. **Top-tie plateau regime ($`m \ge r^2`$, which always includes $`s = 1`$, and includes $`s = 0`$ only if $`m = n`$):**\
   Every $`u^* \in U`$ with $`\mathrm{supp}(u^*) \subseteq T`$ achieves the global minimum with optimal radius $`t^* = M r`$, i.e., $`|z^*| = M r u^*`$.

   * When $`m = r^2`$ (for example $`s = 0`$ with $`m = n`$), $`|z^*| = \frac{M r}{\sqrt{m}}\mathbf{1}_T`$ is **unique** (and at $`s = 0`$, $`|z^*| = M \mathbf{1}`$).
   * When $`m > r^2`$, the global minimizer is **non-unique**: permuting coordinates within $`T`$ produces distinct optimal magnitude vectors.

2. **Thresholded regime ($`m < r^2 < n`$):**\
   There exists a **unique** threshold $`\mu^* < M`$ such that $`q^* := (a - \mu^* \mathbf{1})_+`$ satisfies $`\|q^*\|_1 / \|q^*\|_2 = r`$ and has support size $`k = |\mathrm{supp}(q^*)| > r^2`$. The optimal magnitude vector $`|z^*|`$ is **unique** and given by:

```math
u^{\ast} = \frac{q^{\ast}}{\|q^{\ast}\|_2}
```

```math
t^{\ast} = a^\top u^{\ast}
```

```math
|z^{\ast}| = (a^\top u^{\ast}) u^{\ast}
```

   (Note: $`z^*`$ itself is unique unless $`\mu^* < 0`$ and at least one coordinate has $`y_i = 0`$, in which case $`z_i^* = \pm t^* u_i^*`$ are both globally optimal.)

3. **Uniform-magnitude boundary ($`s = 0`$ and $`m < n`$):** here $`U = \lbrace \mathbf{1}/\sqrt{n} \rbrace`$, so the unique optimal magnitude is $`|z^*| = \bar a\,\mathbf{1}`$ with $`\bar a = \frac1n\sum_i a_i`$. No finite threshold exists. Signs are free where $`y_i = 0`$.

Separately, if $`y = 0`$, then $`\inf_{z \in \mathcal{C}_s} \frac{1}{2}\|z\|_2^2 = 0`$ is not attained on $`\mathcal{C}_s`$.

**Proof.**

**Step 1: Radial reduction and dual certificate.**\
Because $`\|z\|_1`$ and $`\|z\|_2`$ depend only on $`|z|`$, membership $`z \in \mathcal{C}_s`$ is invariant under coordinate sign flips. Expanding $`\|z - y\|_2^2 = \|z\|_2^2 + \|y\|_2^2 - 2\sum_{i=1}^n z_i y_i`$ shows that aligning $`\mathrm{sign}(z_i) = \mathrm{sign}(y_i)`$ whenever both $`z_i \neq 0`$ and $`y_i \neq 0`$ strictly lowers the objective compared to any sign mismatch, whereas coordinates with $`y_i = 0`$ contribute $`0`$ under either sign. Writing $`|z| = t u`$ with $`t > 0`$ and $`u \in U`$, the objective separates into:

```math
\frac{1}{2}\|t u - a\|_2^2 = \frac{1}{2}\|a\|_2^2 - t\,(a^\top u) + \frac{1}{2}t^2
```

For any fixed $`u \in U`$ with $`a^\top u > 0`$, the unique unconstrained minimizer over $`t > 0`$ is $`t(u) = a^\top u > 0`$, giving objective value $`\frac{1}{2}\|a\|_2^2 - \frac{1}{2}(a^\top u)^2`$. Thus minimizing $`\frac{1}{2}\|z - y\|_2^2`$ over $`\mathcal{C}_s`$ is equivalent to maximizing $`a^\top u`$ over $`U`$ Here $`\max_{u \in U} a^\top u > 0`$ always holds: $`U`$ is nonempty (Step 2 with $`m = n`$) and permutation invariant, so some $`u \in U`$ has a positive entry at an index where $`a_i = M`$. Points with $`a^\top u \le 0`$ only give values of at least $`\frac12\|a\|_2^2`$ and are never optimal.

Now let $`u \in U`$ and $`\mu \le M`$ be arbitrary. Using $`\mathbf{1}^\top u = r`$, $`u \ge 0`$, $`a - \mu\mathbf{1} \le (a - \mu\mathbf{1})_+`$, and Cauchy–Schwarz with $`\|u\|_2 = 1`$:

```math
a^\top u = \mu(\mathbf{1}^\top u) + (a - \mu\mathbf{1})^\top u \le \mu r + (a - \mu\mathbf{1})_+^\top u \le \mu r + \|(a - \mu\mathbf{1})_+\|_2 = F(\mu)
```

Consequently, any $`u^* \in U`$ and $`\mu^* \le M`$ that achieve equality $`a^\top u^* = F(\mu^*)`$ automatically prove that $`u^*`$ maximizes $`a^\top u`$ over $`U`$ (with existence coming directly by construction).

**Step 2: Case $`m \ge r^2`$ (including $`s = 1`$, and $`s = 0`$ when $`m = n`$).**\
Take $`\mu = M`$, so $`q(M) = 0`$ and $`F(M) = M r`$. Thus $`a^\top u \le M r`$ for all $`u \in U`$, with equality if and only if $`u_i = 0`$ whenever $`a_i < M`$, i.e., $`\mathrm{supp}(u) \subseteq T`$. Because $`m = |T| \ge r^2 \ge 1`$, an explicit point $`u^* \in U`$ supported on $`T`$ is given on $`T`$ (ordering $`T = \lbrace i_1, \dots, i_m \rbrace`$) by:

```math
u_{i_1}^{\ast} = \frac{r + \sqrt{(m - 1)(m - r^2)}}{m}
```

```math
u_{i_2}^{\ast} = \dots = u_{i_m}^{\ast} = \frac{r - u_{i_1}^{\ast}}{m - 1}
```

and $`u_i^* = 0`$ for $`i \notin T`$ (when $`m = 1`$, $`r = 1`$ and $`u_{i_1}^* = 1`$). Direct algebra confirms $`u^* \ge 0`$, $`\sum_{j=1}^m u_{i_j}^* = r`$, and $`\sum_{j=1}^m (u_{i_j}^*)^2 = 1`$, while $`a^\top u^* = M r = F(M) > 0`$.

* When $`m = r^2`$, Cauchy–Schwarz on $`T`$ gives $`r = \mathbf{1}_T^\top u \le \sqrt{m}\|u\|_2 = r`$, forcing $`u_{i_1}^* = \dots = u_{i_m}^* = 1/\sqrt{m}`$ uniquely. If $`s = 0`$ and $`m = n`$, then $`r = \sqrt{n}`$, giving $`u^* = \frac{1}{\sqrt{n}}\mathbf{1}`$ and $`|z^*| = (M\sqrt{n})u^* = M\mathbf{1}`$. At $`s = 1`$, $`r = 1 \le \sqrt{m}`$, giving $`u^* = e_{i_1}`$ and $`|z^*| = M e_{i_1}`$ (unique if $`m = 1`$).
* When $`m > r^2`$, $`u_{i_1}^* > u_{i_2}^*`$, so permuting coordinates within $`T`$ yields distinct maximizers in $`U`$.

**Step 2b: Case $`s = 0`$, $`m < n`$.**\
Cauchy–Schwarz gives $`\mathbf{1}^\top u \le \sqrt{n}`$ with equality only for $`u = \mathbf{1}/\sqrt{n}`$. Hence $`t^* = a^\top u = \sqrt{n}\,\bar a`$ and $`|z^*| = \bar a\,\mathbf{1}`$.

**Step 3: Case $`m < r^2 < n`$.**\
Sort $`a`$ descending as $`a_{(1)} \ge \dots \ge a_{(n)} \ge 0`$ with $`a_{(1)} = M`$, and define the normalized gaps $`g_j := (M - a_{(j)})/M \in [0, 1]`$ for $`j = 1, \dots, n`$, with $`g_{n+1} := +\infty`$. Parameterize $`\mu < M`$ by $`\tau := (M - \mu)/M > 0`$, so $`q_{(j)} = M(\tau - g_j)_+`$. For $`p \in \lbrace 1, 2 \rbrace`$, define $`S_p(\tau) := \sum_{j=1}^n (\tau - g_j)_+^p`$ and $`\phi(\tau) := S_1(\tau) / \sqrt{S_2(\tau)} = \|q\|_1 / \|q\|_2`$.

On any open interval between consecutive distinct gaps where $`k = |\lbrace j : g_j < \tau \rbrace|`$ indices are active, $`S_1'(\tau) = k`$ and $`S_2'(\tau) = 2 S_1(\tau)`$, so:

```math
\frac{d}{d\tau}\log \phi(\tau) = \frac{k}{S_1(\tau)} - \frac{S_1(\tau)}{S_2(\tau)} = \frac{k S_2(\tau) - S_1(\tau)^2}{S_1(\tau) S_2(\tau)} \ge 0
```

by Cauchy–Schwarz, with equality if and only if all $`k`$ active gaps are equal.

* On $`(0, g_{m+1}]`$ (note $`m < n`$, so $`g_{m+1}`$ is a finite gap, and $`g_{m+1} > 0`$ by the definition of $`T`$), the active gaps are $`g_1 = \dots = g_m = 0`$, so $`\phi(\tau) \equiv \sqrt{m} < r`$.
* For $`\tau > g_{m+1}`$, at least two distinct active gaps appear ($`0`$ and $`g_{m+1} > 0`$), so $`\phi(\tau)`$ is **strictly increasing** and continuous on $`[g_{m+1}, \infty)`$ with $`\lim_{\tau \to \infty} \phi(\tau) = \sqrt{n} > r`$.

By continuity and strict monotonicity on $`[g_{m+1}, \infty)`$, there exists a **unique** $`\tau^* > g_{m+1}`$ (hence a unique $`\mu^* = M(1 - \tau^*) < M`$) such that $`\phi(\tau^*) = r`$. Since $`\phi(\tau^*) = r`$ with $`k`$ active indices, Cauchy–Schwarz gives $`r^2 = S_1(\tau^*)^2 / S_2(\tau^*) < k`$ (strictly, as the active gaps are not all equal), so $`k > r^2`$. Setting $`u^* = q(\mu^*)/\|q(\mu^*)\|_2 \in U`$ achieves equality in both inequalities of Step 1 ($`a^\top u^* = F(\mu^*) > 0`$). Moreover, any maximizer $`\tilde{u} \in U`$ must also attain $`a^\top \tilde{u} = F(\mu^*)`$, which forces equality in Cauchy–Schwarz $`(a - \mu^*\mathbf{1})_+^\top \tilde{u} = \|(a - \mu^*\mathbf{1})_+\|_2 \|\tilde{u}\|_2`$, proving that $`u^*`$ is the **unique** maximizer in $`U`$.

Finally, if $`y = 0`$, then $`\frac{1}{2}\|z\|_2^2 > 0`$ for all $`z \in \mathcal{C}_s`$ while $`\frac{1}{2}\|t u\|_2^2 = \frac{1}{2}t^2 \to 0`$ as $`t \to 0^+`$ for any $`u \in U`$, so the infimum is not attained. $`\blacksquare`$

### Remark 1 (Convex Dual Interpretation)

The function $`F(\mu) = \mu r + \|(a - \mu\mathbf{1})_+\|_2`$ is convex on $`(-\infty, M]`$ with derivative $`F'(\mu) = r - \phi(\mu)`$ wherever $`q(\mu) \neq 0`$. Thus $`\mu^*`$ is precisely the global minimizer of the 1D convex dual objective $`F(\mu)`$: in the thresholded regime $`m < r^2 < n`$, $`F'(\mu^*) = r - \phi(\mu^*) = 0`$; in the plateau regime $`m \ge r^2`$, $`F'(\mu) = r - \phi(\mu) \le r - \sqrt{m} \le 0`$ on $`(-\infty, M)`$, (using $`\phi \ge \sqrt{m}`$, since $`\phi`$ is nondecreasing in $`\tau`$), so $`F`$ attains its minimum at $`\mu^* = M`$ (not uniquely when $`m = r^2 < n`$, where $`F`$ is flat on $`[M(1 - g_{m+1}), M]`$). When $`s = 0`$ and $`m < n`$, the infimum of $`F`$ is approached as $`\mu \to -\infty`$ and is not attained.

### Corollary 1 (Equivalence to Fixed-Norm Hoyer Projection)

Maximizing $`a^\top u`$ over $`U = \lbrace u \in \mathbb{R}_+^n : \|u\|_2 = 1,\ \mathbf{1}^\top u = r \rbrace`$ is identical to solving the fixed-norm Euclidean projection onto $`U`$:

```math
\arg\min_{u \in U} \frac{1}{2}\|u - a\|_2^2 = \arg\min_{u \in U} \left(\frac{1}{2}\|u\|_2^2 + \frac{1}{2}\|a\|_2^2 - a^\top u\right) = \arg\max_{u \in U} a^\top u
```

Hence the free-scale projection onto $`\mathcal{C}_s`$ equals the fixed-norm projection onto $`\lbrace z : \|z\|_2 = 1,\ \|z\|_1 = r \rbrace`$ (Hoyer, 2004; Potluru et al., 2013) followed by radial rescaling by $`t^* = a^\top u^* = \|z^*\|_2`$.

---

## 3. Gap-Based Quadratic Solver for the Threshold

Sort $`a = |y|`$ in descending order $`a_{(1)} \ge a_{(2)} \ge \dots \ge a_{(n)} \ge 0`$ with $`M = a_{(1)} > 0`$, and define the normalized gaps:

```math
g_j := \frac{M - a_{(j)}}{M} \in [0, 1], \qquad j = 1, \dots, n, \qquad g_{n+1} := +\infty
```

In the thresholded regime $`m < r^2 < n`$, Step 3 of Theorem 1 shows that $`\phi(\tau)`$ is strictly increasing on $`[g_{m+1}, \infty)`$ and that the unique root $`\tau^* > g_{m+1}`$ has active support size $`k = |\lbrace j : g_j < \tau^* \rbrace| > r^2`$ (so $`k \ge \max(m + 1, \lfloor r^2 \rfloor + 1)`$).

On a candidate bracket $`k \in \lbrace m+1, \dots, n \rbrace`$ with $`g_k < g_{k+1}`$ (meaning $`g_k < \tau \le g_{k+1}`$, where $`g_{n+1} = +\infty`$ allows $`\tau^* > 1`$ when $`\mu^* < 0`$), define the prefix mean and centered sum of squares of the gaps:

```math
\bar{g}_k := \frac{1}{k}\sum_{j=1}^k g_j, \qquad W_k := \sum_{j=1}^k (g_j - \bar{g}_k)^2 > 0
```

Writing $`\tau - g_j = (\tau - \bar{g}_k) - (g_j - \bar{g}_k)`$ for $`j \le k`$ gives:

```math
S_1(\tau) = k(\tau - \bar{g}_k) > 0, \qquad S_2(\tau) = W_k + k(\tau - \bar{g}_k)^2
```

Enforcing $`\phi(\tau)^2 = r^2`$, i.e., $`k^2(\tau - \bar{g}_k)^2 = r^2\left(W_k + k(\tau - \bar{g}_k)^2\right)`$, simplifies to $`k(k - r^2)(\tau - \bar{g}_k)^2 = r^2 W_k`$. For $`k > r^2`$ and $`\tau > \bar{g}_k`$, the unique root on bracket $`k`$ is:

```math
\tau_k = \bar{g}_k + \sqrt{\frac{r^2 W_k}{k(k - r^2)}}
```

Take the first $`k > \max(m, r^2)`$ with $`\tau_k \le g_{k+1}`$, or $`k = n`$. Then $`\tau_k = \tau^*`$.

*Proof.* Let $`\phi_k(\tau) = k(\tau - \bar g_k)/\sqrt{W_k + k(\tau - \bar g_k)^2}`$. Since $`k > m`$, $`W_k > 0`$, so $`\phi_k`$ is strictly increasing, $`\phi_k(\tau_k) = r`$, and $`\phi_k(g_{k+1}) = \phi(g_{k+1})`$ for $`k < n`$. Therefore $`\tau_k \le g_{k+1}`$ holds exactly when $`\tau^* \le g_{k+1}`$. Let $`k^*`$ be the true support size, $`g_{k^*} < \tau^* \le g_{k^*+1}`$. Every eligible $`k < k^*`$ has $`g_{k+1} \le g_{k^*} < \tau^*`$ and fails the test, while $`k^*`$ passes. $`\square`$

---

## 4. Floating-Point Conditioning and Design Choices

1. **Cancellation-Free $`k - r^2`$ for Tiny Sparsity ($`s \to 0^+`$):**\
   When $`s \approx 10^{-16}`$, $`r = \sqrt{n} - s(\sqrt{n} - 1)`$ is within machine epsilon of $`\sqrt{n}`$, so computing $`n - r^2`$ directly loses all significant digits (and can even round to $`\le 0`$). Factoring algebraically via $`\sqrt{n} - r = s(\sqrt{n} - 1)`$ avoids cancellation completely:

```math
D := n - r^2 = (\sqrt{n} - r)(\sqrt{n} + r) = s(\sqrt{n} - 1)(\sqrt{n} + r) > 0
```

   For any $`k`$, $`k - r^2`$ is then computed without catastrophic cancellation as $`(k - n) + D`$.

2. **Overflow-Safe Scaling for Large Inputs ($`M \approx 10^{308}`$):**\
   Computing $`\sum_{i=1}^n y_i^2`$ directly overflows `float64` whenever $`M \gtrsim 10^{154}`$, even though the projected vector $`z^*`$ has magnitude $`\mathcal{O}(M)`$ and is completely representable. Normalizing by $`M = \max_i |y_i|`$ first and multiplying by $`M`$ only at the final step (`(np.dot(a_sorted / M, u) * u) * M`) keeps all intermediate norms in $`[1, \sqrt{n}]`$ across the entire representable IEEE-754 exponent range when gaps are formed as $`(M - a_{(j)})/M`$. The output itself can still exceed $`\max_i |y_i|`$ (for $`y = [1,2,3]`$, $`s = 0.8`$, the largest entry is $`3.238`$), so near the `float64` limit the projection may not be representable and the code raises `OverflowError`.

3. **Large Constant Offsets ($`y = 10^{12} + [0, 1, 2, 3]`$):**\
   Working with normalized gaps $`g_j = (M - a_{(j)})/M`$ and Welford's online centered sum of squares $`W_k`$ isolates the relative differences between coordinates rather than subtracting $`10^{24}`$-scale squares.

4. **Canonical Top-Tie Representative ($`m \ge r^2`$):**\
   When $`m \ge r^2`$, Theorem 1 (Step 2) gives an explicit closed-form maximizer $`u^* \in U`$ supported on $`T`$:

```math
u_{i_1}^{\ast} = \frac{r + \sqrt{(m - 1)(m - r^2)}}{m}
```

```math
u_{i_2}^{\ast} = \dots = u_{i_m}^{\ast} = \frac{r - u_{i_1}^{\ast}}{m - 1}
```

   for $`m > 1`$, and $`u_{i_1}^* = 1`$ for $`m = 1`$.

---

## 5. Worked Numerical Verifications

For $`y = [1, 2, 3]^\top`$ ($`n = 3`$, $`\sqrt{3} \approx 1.73205081`$, $`M = 3`$, $`m = 1`$):

| Target $`s`$ | $`r`$ | $`r^2`$ | Active $`k`$ | Gap Threshold $`\tau^*`$ | Value Threshold $`\mu^* = M(1 - \tau^*)`$ | Radius $`t^* = \Vert z^*\Vert _2`$ | Projection $`z^*`$ | Verified $`h(z^*)`$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` | `1.36602540` | `1.86602540` | `3` | `0.68246579` | `0.95260262` | `3.60152367` | `[0.07421, 1.63992, 3.20564]` | `0.50000000` |
| `0.80` | `1.14641016` | `1.31425626` | `2` | `0.39739868` | `1.80780397` | `3.28007363` | `[0.00000, 0.52205, 3.23826]` | `0.80000000` |

* **Check at $`s = 0.50`$:** Gaps are $`g = [0, 1/3, 2/3]`$. At $`k = 3`$, $`\bar{g}_3 = 1/3`$, $`W_3 = 2/9`$, and $`D = 0.5(\sqrt{3} - 1)(\sqrt{3} + r) \approx 1.13397460`$, giving $`\tau_3 = \frac{1}{3} + \sqrt{\frac{1.86602540 \cdot (2/9)}{3 \cdot 1.13397460}} \approx 0.68246579 > 2/3`$, $`\mu^* = 3(1 - \tau_3) \approx 0.95260262`$, $`t^* \approx 3.60152367`$, and $`z^* \approx [0.07421, 1.63992, 3.20564]^\top`$.
  The smaller candidate $`k = 2`$ is rejected first, because $`\tau_2 \approx 0.788 > g_3 = 2/3`$.
* **Check at $`s = 0.80`$:** At $`k = 2`$, $`\bar{g}_2 = 1/6`$, $`W_2 = 1/18`$, giving $`\tau_2 = \frac{1}{6} + \sqrt{\frac{1.31425626 \cdot (1/18)}{2 \cdot 0.68574374}} \approx 0.39739868 \in (1/3, 2/3]`$, $`\mu^* = 3(1 - \tau_2) \approx 1.80780397`$, $`t^* \approx 3.28007363`$, and $`z^* \approx [0.00000, 0.52205, 3.23826]^\top`$.

---

## 6. Related Work

Exact algorithms for Hoyer-type $`\ell_1 / \ell_2`$ projections are well established in the sparse matrix factorization and dictionary learning literature:

* **Hoyer (2004):** Introduced the $`\ell_1/\ell_2`$ sparseness measure for Non-negative Matrix Factorization (NMF) and gave an iterative alternating projection algorithm onto the intersection of $`\ell_1`$ and $`\ell_2`$ spheres (*Journal of Machine Learning Research*, 5:1457–1469).
* **Potluru, Plis, Le Roux, Pearlmutter, Calhoun, & Hayes (2013):** *Block Coordinate Descent for Sparse NMF* (`arXiv:1301.3527`) that gave an exact sort-based $`\mathcal{O}(n \log n)`$ Euclidean projection onto the Hoyer sparseness constraint by evaluating sorted candidate support sizes.
* **Thom & Palm (2013):** *Sparse Activity and Sparse Connectivity in Supervised Learning* (*Journal of Machine Learning Research*, 14:1091–1143) that established exact properties and algorithms for Hoyer sparseness projections in neural learning.
* **Thom, Rapp, & Palm (2015):** *Efficient Dictionary Learning with Sparseness-Enforcing Projections* (*International Journal of Computer Vision*, 114(2):168–194).
* **Thom & Palm (2013):** *Efficient Sparseness-Enforcing Projections* (`arXiv:1303.5259`), linear-time and constant-space algorithms.
* **Liu, Wang and Song (2020):** *Projections onto the Intersection of a One-Norm Ball or Sphere and a Two-Norm Ball or Sphere* (*J Optim Theory Appl **187***, 520-534).
* **Ohib, Gillis, Dalmasso, Shah, Potluru, & Plis (2022):** *Explicit Group Sparse Projection with Applications to Deep Learning and NMF* (*Transactions on Machine Learning Research*, `arXiv:1912.03896`) that generalized Hoyer sparseness to *group* sparsity across multiple vectors simultaneously via a shared Lagrange multiplier solved with Newton's method.

As noted in Corollary 1, the free-scale projection onto $`\mathcal{C}_s`$ reduces directly to the fixed-norm projection onto $`U`$ followed by rescaling by $`a^\top u^*`$. 
The soft-thresholding representations is known (Thom, Rapp & Palm, 2015). What this note offers is a simple, self-contained proof of the projection characterization via the dual upper bound that also characterizes all minimizers in tied cases $`F(\mu)`$ together with a scale-normalized $`\mathcal{O}(n \log n)`$ implementation (linear-time methods exist, see above).

---

## 7. Reference NumPy Implementation

```python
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
```
Result:
```python
Tiny s=1e-16       -> h(z*)=0.000000000000, |err|=4.36e-16
Tiny s=1e-12       -> h(z*)=0.000000000001, |err|=4.13e-17
Huge 1e308         -> h(z*)=0.050000000000, |err|=9.71e-17
Subnormal-near     -> h(z*)=0.050000000000, |err|=3.96e-16
Near-tie           -> h(z*)=0.275473900000, |err|=1.11e-16
Offset 1e8         -> h(z*)=0.500000000000, |err|=0.00e+00
Offset 1e12        -> h(z*)=0.500000000000, |err|=0.00e+00
Uniform tie m=3    -> h(z*)=0.500000000000, |err|=2.78e-16
Partial tie m=3    -> h(z*)=0.600000000000, |err|=1.11e-16
Zero-entry neg mu  -> h(z*)=0.100000000000, |err|=1.53e-16
Boundary s=0       -> h(z*)=0.000000000000, |err|=0.00e+00
Boundary s=1       -> h(z*)=1.000000000000, |err|=0.00e+00
All feasibility and dual optimality assertions passed.
```

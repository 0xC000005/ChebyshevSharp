---
title: Mathematical Concepts
---

# Mathematical Concepts

This page covers the mathematical foundations behind ChebyshevSharp. Understanding these concepts is not required to use the library, but they explain *why* Chebyshev interpolation works so well and how the key algorithms operate.

## Why Chebyshev Interpolation?

Polynomial interpolation with equally-spaced points suffers from **Runge's phenomenon** (Runge 1901) -- wild oscillations near interval endpoints that worsen as polynomial degree increases. Chebyshev nodes solve this by clustering near boundaries:

$$x_i = \cos\left(\frac{(2i+1)\pi}{2n}\right), \quad i = 0, \ldots, n-1$$

These are the **Type I Chebyshev nodes** (roots of the Chebyshev polynomial $T_n$), also called Gauss--Chebyshev nodes. ChebyshevSharp stores them in ascending order after mapping to the user-specified domain $[a, b]$:

$$\tilde{x}_i = \frac{a + b}{2} + \frac{b - a}{2}\, x_i$$

### Node Convention

ChebyshevSharp uses `n` Type I root nodes per dimension, with no interval
endpoints, and stores the mapped nodes in ascending order. Coefficient-based
features such as `ErrorEstimate()`, `SobolIndices()`, Fejer-1 integration
weights, and TT coefficient cores all rely on this same node convention.

Endpoint-inclusive Chebyshev--Lobatto grids are also common:

$$y_i = \cos\left(\frac{i\pi}{N}\right), \quad i = 0, \ldots, N,$$

These grids include both endpoints and naturally pair with DCT-I /
Clenshaw--Curtis style formulas. Both Type I and Lobatto grids have logarithmic
Lebesgue growth and spectral convergence for analytic functions, but they are
not storage-compatible. Values sampled on a Lobatto grid cannot be passed
directly to ChebyshevSharp `FromValues()` without resampling or rebuilding on
ChebyshevSharp's Type I nodes. See [Citations](citations.md#node-conventions)
for the source references behind this convention.

The Lebesgue constant for Chebyshev nodes grows only logarithmically:

$$\Lambda_n \leq \frac{2}{\pi}\log(n+1) + 1$$

(Trefethen 2013, Ch. 15), versus exponential growth for equidistant points. This means the Chebyshev interpolant is near-optimal: it approximates the function almost as well as the best polynomial of the same degree.

## Spectral Convergence

For functions analytic in a **Bernstein ellipse** with parameter $\rho > 1$, the interpolation error decays exponentially:

$$|f(x) - p_N(x)| = O(\rho^{-N})$$

Each additional node multiplies accuracy by a constant factor $\rho$. This is **spectral convergence** -- qualitatively faster than any fixed-order method (e.g., cubic splines converge as $O(h^4)$, while Chebyshev interpolation converges as $O(\rho^{-N})$ with $\rho > 1$).

### Bernstein Ellipse

A Bernstein ellipse is an ellipse in the complex plane with foci at $x = -1$ and $x = +1$. The parameter $\rho$ equals the sum of the semi-major and semi-minor axis lengths. Functions analytic inside a larger ellipse (larger $\rho$) converge faster.

**Practical implication:** The convergence rate depends on how far the function's nearest singularity (pole, branch cut, discontinuity) is from the real interval $[-1, 1]$ in the complex plane. For example:

- $f(x) = e^x$ is **entire** (no singularities) -- $\rho = \infty$, superexponential convergence. In practice, 15 nodes suffice for machine precision on $[-1, 1]$.
- $f(x) = 1/(1 + 25x^2)$ has **poles at $x = \pm i/5$** -- the Bernstein ellipse must avoid these poles, limiting $\rho$ and slowing convergence. This is the classic Runge function: equidistant interpolation diverges, but Chebyshev interpolation converges steadily.
- **Black-Scholes option prices** are smooth on practical domains bounded away from zero maturity, zero volatility, and payoff kinks. On such domains, the effective $\rho$ is often large, so 10--15 nodes per dimension can be enough for high accuracy.

For functions with singularities or discontinuities on the real interval itself (e.g., $|x|$ at $x = 0$), the Bernstein ellipse collapses ($\rho \to 1$) and convergence becomes algebraic rather than exponential. In such cases, use `ChebyshevSpline` to place knots at the trouble points and recover spectral convergence on each smooth piece -- see [Piecewise Chebyshev Interpolation](spline.md).

### Kinks vs jumps: how fast the rate degrades

How much accuracy you lose depends on *which* derivative first fails to exist. By Trefethen's smoothness theorem (ATAP Thm 7.2), if $f$ has $\nu$ derivatives with $f^{(\nu)}$ of bounded variation $V$, then $\|f - p_n\|_\infty \le 4V / (\pi \nu (n-\nu)^\nu) = O(n^{-\nu})$.

- A **kink** (a slope corner: $C^0$ but not $C^1$, like $|x|$ or the payoff $\max(K-S,0)$ at the strike) has $\nu = 1$, so convergence is only $O(n^{-1})$ -- roughly ten times the nodes per extra digit. It still converges *uniformly*; the polynomial merely wiggles to fit the corner, with no overshoot.
- A **second-derivative kink** (the value is $C^1$ but $V_{SS}$ jumps -- the situation at an option's early-exercise boundary, where smooth pasting forces the slopes to match) has $\nu = 2$, so $O(n^{-2})$. The value error stays small, but the **second derivative (Gamma) is where the damage shows**.
- A **jump** (not even $C^0$, e.g. a step) is worse: no uniform convergence, plus the **Gibbs phenomenon** -- a persistent $\sim 9\%$ overshoot and ringing near the jump that does not decay as $n$ grows.

All three are cured the same structural way: **do not let the singularity sit inside one smooth approximant -- place a breakpoint (knot) exactly at it**, so each piece's local Bernstein ellipse re-opens and spectral convergence returns per piece. This is what `ChebyshevSpline` does with explicit knots, what [`AutoKnots`](adaptive-refinement.md) attempts automatically, and what Chebfun calls *splitting* (Pachón, Platte & Trefethen, 2010). The same idea applied *in time* -- interpolate only the smooth continuation value and keep the non-smooth `max` exact -- is the design of the [American-option case study](american-option-dynamic-chebyshev.md).

For the full theory, see Trefethen (2013), *Approximation Theory and Approximation Practice*, SIAM, Chapter 8.

## Barycentric Interpolation Formula

The interpolating polynomial is expressed in the **second-form barycentric formula** (Berrut & Trefethen 2004):

$$p(x) = \frac{\displaystyle\sum_{i=0}^{n-1} \frac{w_i\, f_i}{x - x_i}}{\displaystyle\sum_{i=0}^{n-1} \frac{w_i}{x - x_i}}$$

where the barycentric weights $w_i = 1 / \prod_{j \neq i}(x_i - x_j)$ depend **only on node positions**, not on function values. This has two important consequences:

1. **Full pre-computation.** The weights are computed once during `Build()` and reused for every evaluation. Only the function values $f_i$ change when updating the interpolant.
2. **Numerical stability.** The ratio form ensures that the interpolant reproduces constant functions exactly and avoids the catastrophic cancellation that plagues the Lagrange form.

When the evaluation point $x$ coincides with a node $x_j$ (within floating-point tolerance), the formula reduces to $p(x) = f_j$ without division by zero -- ChebyshevSharp handles this case explicitly.

ChebyshevSharp evaluation APIs use a strict domain policy: every finite query coordinate must lie inside the interpolant's declared domain, including endpoints. Points outside the domain are rejected instead of extrapolated, because barycentric interpolation outside the interval has different numerical stability behavior than interpolation on the sampled interval.

The evaluation cost is $O(n)$ per dimension per query point, dominated by the weighted sum.

For the library's ascending first-kind roots, the implementation uses
$w_j = (-1)^j \sin((j+1/2)\pi/n)$. Differentiating $T_n(\cos\theta)=\cos(n\theta)$
at each root gives these weights up to a common factor. That factor cancels
in the interpolation quotient and the differentiation matrix. Omitting it
avoids overflow and underflow in products of physical node differences.

## Multi-Dimensional Extension

For a $d$-dimensional function, ChebyshevSharp uses **dimensional decomposition**:

1. Start with the full tensor of function values at all node combinations (shape $n_1 \times n_2 \times \cdots \times n_d$).
2. Contract one dimension at a time using barycentric interpolation.
3. Each contraction reduces dimensionality by 1 ($d$D $\to$ $(d{-}1)$D $\to$ $\cdots$ $\to$ scalar).

The key performance insight: each contraction step reshapes the tensor so that the contracting dimension becomes either the leading or trailing axis, turning the operation into a **matrix-vector multiply**. ChebyshevSharp routes these multiplies through BLAS GEMV when the problem is large enough (>256 elements), falling back to hand-rolled loops for small problems where call overhead would dominate.

This avoids the curse of dimensionality in the evaluation step -- query cost scales linearly with the number of dimensions: $O(n_1 + n_2 + \cdots + n_d)$ rather than $O(n_1 \times n_2 \times \cdots \times n_d)$. The build cost (populating the tensor) remains $O(\prod_d n_d)$, but this is a one-time upfront cost.

```csharp
// 3D evaluation: 15 x 12 x 10 = 1,800 node tensor
// Query cost: O(15 + 12 + 10) = O(37) -- not O(1,800)
double value = cheb.VectorizedEval(new[] { 100.0, 0.2, 1.0 }, new[] { 0, 0, 0 });
```

## Analytical Derivatives

Derivatives are computed using **spectral differentiation matrices** $D^{(k)}$ (Berrut & Trefethen 2004, Section 9):

$$D^{(1)}_{ij} = \frac{w_j / w_i}{x_i - x_j} \quad (i \neq j), \qquad D^{(1)}_{ii} = -\sum_{k \neq i} D^{(1)}_{ik}$$

Given function values $\mathbf{f}$ at nodes, $D^{(1)} \mathbf{f}$ gives exact derivative values at those same nodes. These derivative values are then interpolated to the query point using the barycentric formula.

Higher-order derivatives use powers of the differentiation matrix: $D^{(k)} = (D^{(1)})^k$. ChebyshevSharp pre-computes and caches these matrices during `Build()` so that requesting second or third derivatives incurs no extra matrix computation at query time.

**Advantages over finite differences:**

- **Same convergence rate as function values.** The derivative of an $n$-node Chebyshev interpolant is an $(n{-}1)$-node Chebyshev interpolant, so derivatives inherit spectral convergence.
- **No step-size tuning.** Finite differences require choosing a step size that balances truncation error against round-off error. Spectral differentiation has no such trade-off.
- **Exact for the interpolant.** The computed derivative is the exact derivative of the interpolating polynomial, not an approximation to it.

```csharp
// Price and Greeks in one call: the differentiation matrices are pre-computed
double[] results = cheb.VectorizedEvalMulti(
    new[] { 100.0, 0.2, 1.0 },
    new[] {
        new[] { 0, 0, 0 },  // price
        new[] { 1, 0, 0 },  // delta (df/dS)
        new[] { 2, 0, 0 },  // gamma (d^2f/dS^2)
        new[] { 0, 1, 0 },  // vega  (df/dsigma)
    }
);
```

## References

- Berrut, J.-P. & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation." *SIAM Review* 46(3):501--517.
- Runge, C. (1901). "Uber empirische Funktionen und die Interpolation zwischen aquidistanten Ordinaten." *Zeitschrift fur Mathematik und Physik* 46:224--243.
- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.* SIAM.
- Ruiz, I. & Zeron, M. (2022). *Machine Learning for Risk Calculations: A Practitioner's View.* Wiley Finance.

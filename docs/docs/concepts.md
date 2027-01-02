---
title: Mathematical Concepts
---

# Mathematical Concepts

This page covers the mathematical foundations behind ChebyshevSharp. Understanding these concepts is not required to use the library, but they explain *why* Chebyshev interpolation works so well and how the key algorithms operate.

## Why Chebyshev Interpolation?

Polynomial interpolation with equally-spaced points suffers from **Runge's phenomenon** [1] -- wild oscillations near interval endpoints that worsen as polynomial degree increases. Chebyshev nodes solve this by clustering near boundaries.

**Definition 1 (Type I nodes).** The $n$ roots of the Chebyshev polynomial $T_n$, also called Gauss--Chebyshev nodes. In ascending order, as ChebyshevSharp stores them, they are

$$
t_i = -\cos\left(\frac{(2i+1)\pi}{2n}\right), \quad i = 0, \ldots, n-1
$$

On a domain $[a, b]$ they become

$$
x_i = \frac{a + b}{2} + \frac{b - a}{2}\, t_i
$$

Three nodes on $[-1, 1]$ are $-\sqrt{3}/2$, $0$ and $\sqrt{3}/2$.

<figure>

![A half circle with six points at equal angles. The points straight below them on the line from -1 to 1 are the nodes. They are 0.26 apart near the end and 0.52 apart in the middle.](../images/chebyshev-nodes-light.svg)
![A half circle with six points at equal angles. The points straight below them on the line from -1 to 1 are the nodes. They are 0.26 apart near the end and 0.52 apart in the middle.](../images/chebyshev-nodes-dark.svg)

<figcaption>Figure 1. Six nodes are six equal steps around a half circle, seen from above. That is why they crowd towards the ends.</figcaption>
</figure>

### Node Convention

ChebyshevSharp uses `n` Type I root nodes per dimension, with no interval
endpoints, and stores the mapped nodes in ascending order. Coefficient-based
features such as `ErrorEstimate()`, `SobolIndices()`, Fejer-1 integration
weights, and TT coefficient cores all rely on this same node convention.

Endpoint-inclusive Chebyshev--Lobatto grids are also common:

$$
y_i = -\cos\left(\frac{i\pi}{N}\right), \quad i = 0, \ldots, N
$$

These grids include both endpoints and naturally pair with DCT-I /
Clenshaw--Curtis style formulas. Both Type I and Lobatto grids have logarithmic
Lebesgue growth and spectral convergence for analytic functions, but they are
not storage-compatible. Values sampled on a Lobatto grid cannot be passed
directly to ChebyshevSharp `FromValues()` without resampling or rebuilding on
ChebyshevSharp's Type I nodes. See [Citations](citations.md#node-conventions)
for the source references behind this convention.

The Lebesgue constant for Chebyshev nodes grows only logarithmically:

$$
\Lambda_n \leq \frac{2}{\pi}\log(n+1) + 1
$$

[2, Ch. 15], versus exponential growth for equidistant points. This means the Chebyshev interpolant is near-optimal: it approximates the function almost as well as the best polynomial of the same degree.

## Spectral Convergence

**Definition 2 (Spectral convergence).** With $n$ nodes, the error falls exponentially:

$$
|f(x) - p(x)| = O(\rho^{-n}), \quad \rho > 1
$$

This holds for functions analytic in a Bernstein ellipse with parameter $\rho$. Each extra node shrinks the [error bound](spline.md#the-bernstein-ellipse) by a factor $\rho$. Fixed-order methods are slower: cubic splines converge as $O(h^4)$.

<figure>

![Largest error against the number of nodes. exp(x) reaches rounding error at about 15 nodes, 1 / (1 + 25x²) falls in a steady line to about 1e-5 at 60 nodes, and |x| stays above 0.01.](../images/convergence-light.svg)
![Largest error against the number of nodes. exp(x) reaches rounding error at about 15 nodes, 1 / (1 + 25x²) falls in a steady line to about 1e-5 at 60 nodes, and |x| stays above 0.01.](../images/convergence-dark.svg)

<figcaption>Figure 2. The smoother the function, the faster the error falls. The kink in |x| makes extra nodes almost useless.</figcaption>
</figure>

### Bernstein Ellipse

**Definition 3 (Bernstein ellipse).** An ellipse in the complex plane with foci at $-1$ and $+1$. Its parameter $\rho$ equals the sum of the semi-major and semi-minor axis lengths. Functions analytic inside a larger ellipse (larger $\rho$) converge faster.

<figure>

![An ellipse around the line from -1 to 1. It passes through the points 0.2i and -0.2i.](../images/bernstein-light.svg)
![An ellipse around the line from -1 to 1. It passes through the points 0.2i and -0.2i.](../images/bernstein-dark.svg)

<figcaption>Figure 3. The largest ellipse for 1 / (1 + 25x²). It stops where the function is infinite, at ±0.2i, which gives ρ = 1.22.</figcaption>
</figure>

**Practical implication:** The convergence rate depends on how far the function's nearest singularity (pole, branch cut, discontinuity) is from the real interval $[-1, 1]$ in the complex plane. For example:

- $f(x) = e^x$ is **entire** (no singularities) -- $\rho = \infty$, superexponential convergence. In practice, 15 nodes suffice for machine precision on $[-1, 1]$.
- $f(x) = 1/(1 + 25x^2)$ has **poles at $x = \pm i/5$** -- the Bernstein ellipse must avoid these poles, limiting $\rho$ and slowing convergence. This is the classic Runge function: equidistant interpolation diverges, but Chebyshev interpolation converges steadily.
- **Black-Scholes option prices** are smooth on practical domains bounded away from zero maturity, zero volatility, and payoff kinks. On such domains, the effective $\rho$ is often large, so 10--15 nodes per dimension can be enough for high accuracy.

For functions with singularities or discontinuities on the real interval itself (e.g., $|x|$ at $x = 0$), the Bernstein ellipse collapses ($\rho \to 1$) and convergence becomes algebraic rather than exponential. In such cases, use `ChebyshevSpline` to place knots at the trouble points and recover spectral convergence on each smooth piece -- see [Piecewise Chebyshev Interpolation](spline.md).

### Kinks vs jumps: how fast the rate degrades

How much accuracy you lose depends on *which* derivative first fails to exist. If $f^{(\nu)}$ has bounded variation $V$, then with $n$ nodes [2, Thm. 7.2]

$$
\|f - p\|_\infty \le \frac{4V}{\pi \nu (n-1-\nu)^\nu} = O(n^{-\nu})
$$

- A **kink** (a slope corner: $C^0$ but not $C^1$, like $|x|$ or the payoff $\max(K-S,0)$ at the strike) has $\nu = 1$, so convergence is only $O(n^{-1})$ -- roughly ten times the nodes per extra digit. It still converges *uniformly*; the polynomial merely wiggles to fit the corner, with no overshoot.
- A **second-derivative kink** (the value is $C^1$ but $V_{SS}$ jumps -- the situation at an option's early-exercise boundary, where smooth pasting forces the slopes to match) has $\nu = 2$, so $O(n^{-2})$. The value error stays small, but the **second derivative (Gamma) is where the damage shows**.
- A **jump** (not even $C^0$, e.g. a step) is worse: no uniform convergence, plus the **Gibbs phenomenon** -- ringing near the jump that does not decay as $n$ grows. For this library's interpolants the overshoot stays at about 14% of the jump, measured with 15 to 121 nodes and the jump at the centre. (The often-quoted 9% is for a truncated series.)

All three are cured the same structural way: **do not let the singularity sit inside one smooth approximant -- place a breakpoint (knot) exactly at it**, so each piece's local Bernstein ellipse re-opens and spectral convergence returns per piece. This is what `ChebyshevSpline` does with explicit knots, what [`AutoKnots`](adaptive-refinement.md) attempts automatically, and what Chebfun calls *splitting* [3]. The same idea applied *in time* -- interpolate only the smooth continuation value and keep the non-smooth `max` exact -- is the design of the [American-option case study](american-option-dynamic-chebyshev.md).

For the full theory, see [2, Ch. 8].

## Barycentric Interpolation Formula

The interpolating polynomial is expressed in the **second-form barycentric formula** [4]:

$$
p(x) = \frac{\displaystyle\sum_{i=0}^{n-1} \frac{w_i\, f_i}{x - x_i}}{\displaystyle\sum_{i=0}^{n-1} \frac{w_i}{x - x_i}}
$$

where the barycentric weights $w_i = 1 / \prod_{j \neq i}(x_i - x_j)$ depend **only on node positions**, not on function values. This has two important consequences:

1. **Full pre-computation.** The weights are computed once during `Build()` and reused for every evaluation. Only the function values $f_i$ change when updating the interpolant.
2. **Numerical stability.** The ratio form reproduces constant functions exactly, and it is numerically stable at Chebyshev nodes.

When the evaluation point $x$ coincides with a node $x_j$ (within floating-point tolerance), the formula reduces to $p(x) = f_j$ without division by zero -- ChebyshevSharp handles this case explicitly.

ChebyshevSharp evaluation APIs use a strict domain policy: every finite query coordinate must lie inside the interpolant's declared domain, including endpoints. Points outside the domain are rejected instead of extrapolated, because barycentric interpolation outside the interval has different numerical stability behavior than interpolation on the sampled interval.

In one dimension, a query costs $O(n)$. The next section covers several dimensions.

For the library's ascending first-kind roots, the implementation uses
$w_j = (-1)^j \sin((j+1/2)\pi/n)$. Differentiating $T_n(\cos\theta)=\cos(n\theta)$
at each root gives these weights up to a common factor. That factor cancels
in the interpolation quotient and the differentiation matrix. Omitting it
avoids overflow and underflow in products of physical node differences.

## Multi-Dimensional Extension

For a $d$-dimensional function, ChebyshevSharp uses **dimensional decomposition**:

1. Start with the full tensor of function values at all node combinations (shape $n_1 \times n_2 \times \cdots \times n_d$).
2. Contract one dimension at a time using barycentric interpolation.
3. Each contraction removes one dimension, from $d$ to $d-1$ and so on down to a single number.

Each contraction is a **matrix-vector multiply**. ChebyshevSharp starts with the first axis, so each step adds scaled rows of contiguous values, which vectorizes well.

The first contraction reads every stored value, so a query costs $O(n_1 n_2 \cdots n_d)$: it grows with the **whole grid**, just as the build does. With 11 nodes per dimension, one evaluation took:

| Dimensions | Grid values | Time |
| ---: | ---: | ---: |
| 3 | 1,331 | 0.3 µs |
| 4 | 14,641 | 1.6 µs |
| 5 | 161,051 | 20 µs |
| 6 | 1,771,561 | 307 µs |

(Core i7-12700K, one thread.) This is why functions of six or more variables usually need [`ChebyshevSlider`](slider.md) or [`ChebyshevTT`](tensor-train.md).

## Analytical Derivatives

Derivatives are computed using **spectral differentiation matrices** $D^{(k)}$ [4, Sec. 9]:

$$
\begin{aligned}
D^{(1)}_{ij} &= \frac{w_j / w_i}{x_i - x_j} \quad (i \neq j), \\
D^{(1)}_{ii} &= -\sum_{k \neq i} D^{(1)}_{ik}
\end{aligned}
$$

Given function values $\mathbf{f}$ at the nodes, $D^{(1)} \mathbf{f}$ holds the derivative of the interpolant, $p'(x_i)$, at those same nodes. These values are then interpolated to the query point using the barycentric formula.

Higher-order derivatives use powers of the differentiation matrix: $D^{(k)} = (D^{(1)})^k$. `Build()` stores only $D^{(1)}$. A query applies it $k$ times to the interpolation weights of that axis, not to the whole tensor, so a derivative costs about the same as a value on all but small grids.

<figure>

![Three error curves. The largest error is 0.0007 in the value, 0.04 in the first derivative and 23 in the second derivative. In both derivatives it sits at the ends of the interval.](../images/derivative-error-light.svg)
![Three error curves. The largest error is 0.0007 in the value, 0.04 in the first derivative and 23 in the second derivative. In both derivatives it sits at the ends of the interval.](../images/derivative-error-dark.svg)

<figcaption>Figure 4. The error of one model of 1 / (1 + 25x²) with 40 nodes. Each curve has its own scale. Every derivative makes the error larger, most of all at the ends.</figcaption>
</figure>

**Advantages over finite differences:**

- **Spectral convergence, with larger errors.** The interpolant has degree at most $n-1$ and its derivative at most $n-2$. Derivative errors also fall exponentially, but they are larger, mostly near the ends of the domain. For $e^x$ on $[-1, 1]$ with 10 nodes, the largest error is `6E-10` in the value and `6E-08` in the first derivative.
- **No step-size tuning.** Finite differences require choosing a step size that balances truncation error against round-off error. Spectral differentiation has no such trade-off.
- **Exact for the interpolant.** The computed derivative is the exact derivative of the interpolating polynomial, not an approximation to it.

```csharp
// Price and Greeks in one call: the differentiation matrices are pre-computed
double[] results = cheb.EvalMulti(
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

1. Runge, C. (1901). "Uber empirische Funktionen und die Interpolation zwischen aquidistanten Ordinaten." *Zeitschrift fur Mathematik und Physik* 46:224--243.
2. Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.* SIAM.
3. Pachón, R., Platte, R. B. & Trefethen, L. N. (2010). "Piecewise-Smooth Chebfuns." *IMA Journal of Numerical Analysis* 30(4):898--916.
4. Berrut, J.-P. & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation." *SIAM Review* 46(3):501--517.

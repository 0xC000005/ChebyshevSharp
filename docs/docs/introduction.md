# Introduction

ChebyshevSharp provides multi-dimensional Chebyshev tensor interpolation with analytical derivatives for .NET applications. It replaces expensive function evaluations with fast polynomial lookups while preserving derivatives to arbitrary order.

## Why Chebyshev Interpolation?

Polynomial interpolation with equally-spaced points suffers from **Runge's phenomenon** — oscillations near interval endpoints that grow exponentially with degree. Chebyshev nodes solve this by clustering near boundaries, achieving **spectral convergence**: for smooth functions, the interpolation error decreases exponentially with the number of nodes.

Specifically, if a function f is analytic inside the Bernstein ellipse with parameter rho > 1, then the Chebyshev interpolant of degree n satisfies:

$$
\| f - p_n \|_\infty \leq C \, \rho^{-n}
$$

where $C$ depends on $f$ but not on $n$. This exponential convergence means that 10-20 nodes per dimension typically suffice for 10-12 digit accuracy on smooth functions [1, Ch. 8].

## How It Works

ChebyshevSharp evaluates the Chebyshev interpolant using the **barycentric interpolation formula** [2]:

$$
p(x) = \frac{\displaystyle\sum_j \frac{w_j}{x - x_j} f_j}{\displaystyle\sum_j \frac{w_j}{x - x_j}}
$$

where $x_j$ are the Chebyshev nodes, $f_j$ are the function values at those nodes, and $w_j$ are the barycentric weights. This formula is numerically stable and evaluates in $O(n)$ time in one dimension.

For multi-dimensional problems, the function values are stored as an N-dimensional tensor and contracted one axis at a time — each contraction is a vectorized matrix-vector multiply. Derivatives are computed analytically via spectral differentiation matrices [2], not finite differences.

## Classes

| Class | Purpose |
|-------|---------|
| `ChebyshevApproximation` | Core multi-dimensional Chebyshev interpolation with analytical derivatives |
| `ChebyshevSpline` | Piecewise Chebyshev interpolation with knots at singularities |
| `ChebyshevSlider` | High-dimensional approximation via the Sliding Technique |
| `ChebyshevTT` | Tensor Train Chebyshev interpolation for 5+ dimensions |

## Typical Use Case: Option Pricing

A common application is replacing slow pricing models with fast Chebyshev interpolants. For example, a 3D Black-Scholes pricer (spot, volatility, maturity) with 15 x 12 x 10 = 1,800 nodes:

```csharp
double BsPrice(double[] x, object? data)
{
    // Your Black-Scholes pricing model
    double S = x[0], sigma = x[1], T = x[2];
    // ... compute call price ...
    return price;
}

var cheb = new ChebyshevApproximation(
    function: BsPrice,
    numDimensions: 3,
    domain: new[] {
        new[] { 80.0, 120.0 },   // spot
        new[] { 0.1, 0.5 },      // volatility
        new[] { 0.25, 2.0 }      // maturity
    },
    nNodes: new[] { 15, 12, 10 }
);
cheb.Build();

// Price, delta, and gamma in one call
double[] results = cheb.VectorizedEvalMulti(
    new[] { 100.0, 0.2, 1.0 },
    new[] {
        new[] { 0, 0, 0 },  // price
        new[] { 1, 0, 0 },  // delta
        new[] { 2, 0, 0 },  // gamma
    }
);
```

The build costs 1,800 function evaluations. On a grid of this size a value then takes about 0.4 µs and each derivative about 0.5 µs on an Intel Core i7-12700K (see [Performance](performance.md)).

For functions with discontinuities or singularities (e.g., digital options, barrier payoffs), use `ChebyshevSpline` to place knots at the trouble points and achieve spectral convergence on each smooth piece. See [Piecewise Chebyshev Interpolation](spline.md) for details.

For high-dimensional problems where a full tensor grid is infeasible, `ChebyshevSlider` partitions the dimensions into small groups and builds a separate interpolant per group around a pivot point, reducing the cost from exponential to additive. See [Sliding Technique](slider.md) for details.

For high-dimensional problems with general cross-variable coupling (where the sliding technique's separability assumption breaks down), `ChebyshevTT` uses Tensor Train decomposition to build from $O(d \cdot n \cdot r^2)$ evaluations instead of $n^d$. Derivatives of the interpolant are analytic, up to order 2 per dimension. See [Tensor Train Interpolation](tensor-train.md) for details.

## Validation and Provenance

ChebyshevSharp is validated with a C# regression suite, deterministic property
tests, package validation, DocFX checks, and selected cross-language reference
fixtures. The repository includes `ref/PyChebyshev/` for contributor-side
cross-validation, but public usage does not require Python or the reference
implementation. See [Testing & Validation](testing-and-validation.md) for local
quality gates and [Performance](performance.md) for evaluation times.

## References

See [Citations](citations.md) for the references used by this page.

1. Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.* SIAM.
2. Berrut, J.-P. & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation." *SIAM Review* 46(3):501-517.
3. Ruiz, I. & Zeron, M. (2022). *Machine Learning for Risk Calculations: A Practitioner's View.* Wiley Finance.
4. Good, I. J. (1961). "The Colleague Matrix, a Chebyshev Analogue of the Companion Matrix." *The Quarterly Journal of Mathematics* 12(1):61-68.

---
title: Computing Greeks
---

# Computing Greeks

For dense approximations and splines, ChebyshevSharp computes option Greeks
(and any partial derivatives) analytically using spectral differentiation
matrices. `ChebyshevTT` differentiates its Chebyshev basis analytically because
it does not store the full dense tensor.

## Derivative Specification

Derivatives are specified as an array of integers, one per dimension. Each integer
is the derivative order with respect to that dimension.

For a 5D function $V(S, K, T, \sigma, r)$:

| Greek | `derivativeOrder` | Mathematical |
|-------|-------------------|--------------|
| Price | `[0, 0, 0, 0, 0]` | $V$ |
| Delta | `[1, 0, 0, 0, 0]` | $\partial V / \partial S$ |
| Gamma | `[2, 0, 0, 0, 0]` | $\partial^2 V / \partial S^2$ |
| Vega  | `[0, 0, 0, 1, 0]` | $\partial V / \partial \sigma$ |
| Rho   | `[0, 0, 0, 0, 1]` | $\partial V / \partial r$ |

For dense approximations and splines, any combination is valid up to
`MaxDerivativeOrder`. For example, cross-gamma
$\partial^2 V / \partial S \, \partial \sigma$ would be `[1, 0, 0, 1, 0]`:

```csharp
// Cross-gamma: d²V / dS dsigma
double crossGamma = cheb.VectorizedEval(point, new[] { 1, 0, 0, 1, 0 });
```

## Example: Black-Scholes Greeks

```csharp
using ChebyshevSharp;

double BlackScholesCall(double[] x, object? data)
{
    double S = x[0], K = x[1], T = x[2], sigma = x[3], r = x[4];
    // ... your pricing function here
    return price;
}

var cheb = new ChebyshevApproximation(
    function: BlackScholesCall,
    numDimensions: 5,
    domain: new[]
    {
        new[] { 80.0, 120.0 },   // Spot
        new[] { 90.0, 110.0 },   // Strike
        new[] { 0.25, 1.0 },     // Maturity
        new[] { 0.15, 0.35 },    // Volatility
        new[] { 0.01, 0.08 }     // Rate
    },
    nNodes: new[] { 11, 11, 11, 11, 11 }
);
cheb.Build();

double[] point = { 100.0, 100.0, 1.0, 0.25, 0.05 };

// All Greeks at once (most efficient)
double[] results = cheb.VectorizedEvalMulti(point, new[]
{
    new[] { 0, 0, 0, 0, 0 },  // Price
    new[] { 1, 0, 0, 0, 0 },  // Delta
    new[] { 2, 0, 0, 0, 0 },  // Gamma
    new[] { 0, 0, 0, 1, 0 },  // Vega
    new[] { 0, 0, 0, 0, 1 },  // Rho
});

double price = results[0];
double delta = results[1];
double gamma = results[2];
double vega  = results[3];
double rho   = results[4];
```

`VectorizedEvalMulti` computes the interpolation weights once for all requested orders. On
small grids that saves some time. On this 5-D grid it takes as long as five separate
`VectorizedEval` calls, so use whichever is clearer.

## How It Works

1. **At build time**: Pre-compute the spectral differentiation matrix $D$ from the
   Chebyshev node positions. This matrix maps function values at nodes to derivative
   values at those same nodes.
2. **At query time**: Compute the barycentric interpolation weights for each dimension.
   For a derivative of order $m$ in some dimension, multiply that dimension's weights by
   $D$ from the right, $m$ times.
3. **Contract** the tensor with these weights, exactly as for a value. The tensor itself is
   never multiplied by $D$, so a derivative costs about the same as a value.

This provides **exact derivatives of the interpolating polynomial**. Because the
differentiation matrix computes derivatives of the degree-$n$ polynomial $p(x)$
exactly (within machine precision), and $p(x)$ converges spectrally to $f(x)$,
the derivative $p'(x)$ also converges spectrally to $f'(x)$
(Trefethen 2013, Ch. 11).

Mathematically, the spectral differentiation matrix $D$ satisfies:

$$
(D \mathbf{v})_i = p'(x_i), \quad \text{where } p \text{ interpolates } \mathbf{v} \text{ at nodes } x_0, \ldots, x_{n-1}
$$

For the barycentric differentiation matrix formulas, see Berrut & Trefethen (2004), Section 9.

## MaxDerivativeOrder

The `maxDerivativeOrder` constructor parameter (default 2) controls the largest
per-dimension derivative order accepted by the evaluation APIs. Dense interpolants
compute the $k$-th derivative by applying $D$ repeatedly. If you need third-order
derivatives, set it to 3:

```csharp
var cubic = new ChebyshevApproximation(
    function: (x, _) => Math.Sin(x[0] + x[1] * x[2]),
    numDimensions: 3,
    domain: new[] { new[] { 0.0, 1.0 }, new[] { 0.0, 1.0 }, new[] { 0.0, 1.0 } },
    nNodes: new[] { 15, 15, 15 },
    maxDerivativeOrder: 3
);
cubic.Build();

// Third derivative along the first input
double d3f = cubic.VectorizedEval(new[] { 0.5, 0.5, 0.5 }, new[] { 3, 0, 0 });
```

Higher derivative orders require more nodes for accurate results. A practical
starting point is to increase the node count with the requested derivative
order, then validate the Greek against an analytical formula, a refined grid, or
an independent finite-difference check.

> **Runtime validation.** Evaluating a derivative order higher than `maxDerivativeOrder`
> throws `ArgumentOutOfRangeException`. If you need third-order Greeks, set
> `maxDerivativeOrder: 3` in the constructor.

## Accuracy

For the 5-D Black-Scholes call above, with a 2% dividend yield, compared with the closed
formulas on nine evenly spaced points per dimension, edges included. Each entry is the
largest error divided by the largest value of that Greek:

| Nodes per dimension | Price | Delta | Gamma | Vega | Rho |
|---:|---:|---:|---:|---:|---:|
| 11 | 0.001% | 0.23% | 7.8% | 0.04% | 0.004% |
| 13 | 0.0001% | 0.04% | 1.8% | 0.006% | 0.0005% |
| 15 | 0.00001% | 0.005% | 0.34% | 0.0009% | 0.0001% |

**Gamma needs the most nodes**, because each derivative magnifies the error. These are worst
cases. At spot and strike 100, one year and 25% volatility, every Greek is within 0.0002% with
11 nodes. Where a Greek is almost zero, for example far out of the money, its *relative* error
can be very large.

> **Tensor Train derivatives.** `ChebyshevTT` differentiates the Chebyshev basis
> analytically, up to order 2 per dimension, without forming the full tensor.
> The result is exact for the fitted interpolant, so its accuracy depends on the
> node counts and rank error. Validate important Greeks against analytical
> formulas or held-out checks. See
> [Tensor Train Interpolation](tensor-train.md) for details.

> **Slider cross-group derivatives.** In `ChebyshevSlider`, the additive decomposition
> means that derivatives with respect to variables in **different groups** are exactly
> zero. For example, if dimensions 0--1 form one group and dimensions 2--4 form another,
> then $\partial^2 V / \partial x_0 \, \partial x_2 = 0$ identically. Only derivatives
> within the same group are non-trivial. `EvalMulti` is available on sliders for
> convenience, but it evaluates each order separately.
> See [Sliding Technique](slider.md#derivatives).

## References

- Berrut, J.-P. & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation."
  *SIAM Review* 46(3):501--517.
- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.*
  SIAM. Chapter 11.

---
title: Evaluation Methods
---

# Evaluation Methods

## Batch Evaluation

Evaluate the interpolant at multiple points in a single call. Supported by `ChebyshevApproximation` (`VectorizedEvalBatch`), `ChebyshevSpline` (`EvalBatch`), and `ChebyshevTT` (`EvalBatch`). `ChebyshevSlider` does not support batch evaluation.

```csharp
double[][] points = new[]
{
    new[] { 100.0, 0.2, 1.0 },
    new[] { 105.0, 0.3, 0.5 },
    new[] { 95.0,  0.15, 1.5 }
};

double[] values = cheb.VectorizedEvalBatch(points, new[] { 0, 0, 0 });
```

`VectorizedEvalBatch` loops over the points. For a derivative at many points it differentiates
the grid once and reuses it. That is much faster than your own loop in one dimension and can
help in two. In three or more dimensions it takes about as long as your own loop.

## Which Method

`ChebyshevApproximation` provides several evaluation methods for different use cases:

| Method | Use case |
|--------|----------|
| `VectorizedEval` | Single point, single derivative order. Recommended for most uses. |
| `Eval` | Same as `VectorizedEval`. |
| `VectorizedEvalBatch` | Multiple points, same derivative order. Loops over the points. |
| `VectorizedEvalMulti` | Single point, multiple derivative orders (e.g., price plus selected Greeks). Shares barycentric weight computation across outputs. |

`ChebyshevSpline` and `ChebyshevSlider` provide `Eval` and `EvalMulti` with the same signatures. `ChebyshevSpline` also supports `EvalBatch`.

`ChebyshevTT` provides `Eval`, `EvalBatch`, and `EvalMulti`. Note that `EvalMulti` differentiates the Chebyshev basis analytically, supporting derivative orders 0, 1, and 2 per dimension. See [Tensor Train Interpolation](tensor-train.md) for details.

## Multi-Output Evaluation

Compute the function value and multiple derivatives at the same point in a single call using `VectorizedEvalMulti`. This shares intermediate barycentric weight computation across all requested outputs:

```csharp
// Black-Scholes 3D: (spot, volatility, maturity)
// Compute price and selected Greeks at one point
int[][] derivativeOrders = new[]
{
    new[] { 0, 0, 0 },  // value (price)
    new[] { 1, 0, 0 },  // delta (df/dS)
    new[] { 2, 0, 0 },  // gamma (d²f/dS²)
    new[] { 0, 1, 0 },  // vega  (df/dsigma)
    new[] { 0, 0, 1 },  // df/dT for time to maturity T
};

double[] results = cheb.VectorizedEvalMulti(
    new[] { 100.0, 0.2, 1.0 },
    derivativeOrders
);

double price = results[0];
double delta = results[1];
double gamma = results[2];
double vega  = results[3];
double theta = -results[4];
```

These are raw derivatives. Desks usually quote them in other units:

| Greek | Raw derivative | Usual quote |
|---|---|---|
| Vega | per 1.00 of volatility | divide by 100 for one volatility point |
| Theta | $-\partial V / \partial T$, per year | divide by 365 for one calendar day |
| Rho | per 1.00 of rate | divide by 10,000 for one basis point |

The saving is small. On a 15 × 12 × 10 grid, a price and three derivatives took 1.5 µs together and
1.8 µs as separate calls. On an 11-node 5-D grid there was no difference. Use it because it is
convenient, not for speed.

For derivative orders and accuracy, see [Computing Greeks](greeks.md).

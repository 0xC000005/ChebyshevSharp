---
title: Evaluation Methods
---

# Evaluation Methods

## Batch Evaluation

`EvalBatch` evaluates a model at many points in one call:

```csharp
double[][] points = new[]
{
    new[] { 100.0, 0.2, 1.0 },
    new[] { 105.0, 0.3, 0.5 },
    new[] { 95.0,  0.15, 1.5 }
};

double[] values = cheb.EvalBatch(points);
double[] deltas = cheb.EvalBatch(points, new[] { 1, 0, 0 });
```

`EvalBatch` loops over the points. For a derivative at many points, dense models and splines
differentiate the grid once and reuse it. That is much faster than your own loop in one dimension and can
help in two. In three or more dimensions it takes about as long as your own loop.

Pass a list of orders to get several derivatives at every point. The result has one row per point
and one entry per order:

```csharp
double[][] table = cheb.EvalBatch(points, new[]
{
    new[] { 0, 0, 0 },  // value
    new[] { 1, 0, 0 },  // delta
    new[] { 0, 1, 0 },  // vega
});
double firstDelta = table[0][1];
```

A [tensor train](tensor-train.md#batch-evaluation) shares most of the work between the orders. The
other classes work through the orders one by one.

## Which Method

All four classes have the same three methods:

| Method | Use case |
|--------|----------|
| `Eval` | One point: the value, or one derivative. Recommended for most uses. |
| `EvalBatch` | Many points: the values, one derivative, or several derivatives at each. |
| `EvalMulti` | One point: several derivatives, for example a price and its Greeks. |

Without derivative orders, `Eval` and `EvalBatch` return values. Derivatives go up to
`maxDerivativeOrder` per dimension, 2 by default.

## Multi-Output Evaluation

Compute the function value and multiple derivatives at the same point in a single call using `EvalMulti`. Dense models and splines compute the interpolation weights once for all of them. A tensor train shares most of the work between the orders:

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

double[] results = cheb.EvalMulti(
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

On dense models the saving is small. On a 15 × 12 × 10 grid, a price and three derivatives took 1.5 µs
together and 1.8 µs as separate calls. On an 11-node 5-D grid there was no difference. There, use it
because it is convenient, not for speed. On a [tensor train](tensor-train.md#batch-evaluation) it is much faster.

For derivative orders and accuracy, see [Computing Greeks](greeks.md).

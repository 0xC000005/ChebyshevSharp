---
title: Error Estimation
---

# Error Estimation

## Introduction

After building a Chebyshev interpolant, you often want to know how accurate it
is without comparing against the true function at thousands of test points.
`ErrorEstimate()` provides a convergence diagnostic using the tensor of function
values already stored by the interpolant. It computes Chebyshev coefficients
from 1-D slices on demand and caches the resulting estimate.

Adaptive builds also check the function between nodes. The reported estimate
includes the observed validation error, which can be much larger than the
coefficient tail on an under-resolved grid. Dense `Clone()` preserves this
estimate. JSON saves it for dense fits and for each adaptive spline piece.
The portable binary format does not store the estimate, so those files can
only recover the coefficient tail.
Neither diagnostic bounds the error across the whole domain.

This is useful for:

- **Validating node counts** -- check whether your grid is fine enough before deploying.
- **Adaptive refinement** -- increase nodes in dimensions where the error is large.

It cannot see what a slider leaves out. For $x_1 x_2$ with one group per input and
pivot $(0, 0)$, the estimate is 0 while the model is off by 1 at the corners of
$[-1, 1]^2$. [Test the partition](slider.md#validate-the-partition) instead.

## Quick Start

```csharp
using ChebyshevSharp;

double f(double[] x)
{
    return Math.Sin(x[0]) * Math.Cos(x[1]);
}

var cheb = new ChebyshevApproximation(f, new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 15, 15 });
cheb.Build();
Console.WriteLine($"Error estimate: {cheb.ErrorEstimate():E2}");
```

No extra function evaluations are needed -- the estimate is computed from the
tensor of function values that `Build()` or `FromValues()` already stored.

## Mathematical Background

### Chebyshev Series Expansion

Any sufficiently smooth function on $[-1, 1]$ can be expanded in Chebyshev polynomials:

$$
f(x) = \sum_{k=0}^{\infty} c_k\, T_k(x)
$$

where $T_k$ is the Chebyshev polynomial of the first kind of degree $k$, and $c_k$ are the expansion coefficients. When we interpolate with $n$ nodes, we compute a degree-$(n{-}1)$ polynomial that implicitly truncates this series:

$$
p_n(x) = \sum_{k=0}^{n-1} \hat{c}_k\, T_k(x)
$$

The interpolation error $f(x) - p_n(x)$ comes from two sources: (1) the omitted high-degree terms $c_n, c_{n+1}, \ldots$ and (2) aliasing, where these omitted terms fold back onto the computed coefficients. For well-resolved functions, both sources are small when the trailing coefficients are small.

### Why the Last Coefficient Estimates the Error

For a function analytic in a [Bernstein ellipse](concepts.md#bernstein-ellipse) with parameter $\rho > 1$, the Chebyshev coefficients satisfy $|c_k| = O(\rho^{-k})$. When the coefficients decay steadily at that rate, the last included coefficient $|c_{n-1}|$ suggests the size of both errors:

1. **The omitted tail.** If each coefficient is about $\rho$ times smaller than the one before, the omitted terms add up to about $|c_{n-1}| / (\rho - 1)$.
2. **Aliasing.** The omitted terms that fold back onto lower coefficients have the same size.

Real coefficients need not decay steadily, and the computed $\hat{c}_{n-1}$ is itself changed by aliasing. $T_3(x) = 4x^3 - 3x$ is zero at all three nodes of a three-node grid, so the fit is zero and so is the estimate, up to rounding. The error at $x = 1$ is 1.

For an even or odd function every other coefficient is zero, so $|c_{n-1}|$ alone can be zero whatever the error. ChebyshevSharp therefore uses the larger of the last two.

The practical rule: **a large tail means that you need more nodes. A small tail is a good sign, not proof.** Check the values and derivatives you need at points that are not grid nodes.

> **Warning: Heuristic, not a formal bound.**
> This estimate is an empirical proxy, not a rigorous upper bound. Slowly
> decaying coefficients, unresolved oscillations, or aliasing can make the
> estimate optimistic. Use it as a convergence diagnostic and validate against
> independent points or known solutions when accuracy matters.

<figure>

![The function wiggles between -1 and 1. The model is a flat line at zero, because the function is zero at all three nodes.](../images/aliasing-light.svg)
![The function wiggles between -1 and 1. The model is a flat line at zero, because the function is zero at all three nodes.](../images/aliasing-dark.svg)

<figcaption>Figure 1. A wrong model with a perfect error estimate. The function is zero at all three nodes, so the model is zero everywhere.</figcaption>
</figure>

For automatic node selection, ChebyshevSharp does not rely on this coefficient
proxy alone. Before accepting a candidate auto-N grid, it also evaluates the
original function on denser off-grid Type-I probe nodes along each auto-sized
dimension, and at two more points inside the domain, and compares those values
against the interpolant. This catches many cases where aliasing makes the last
coefficient accidentally small. It cannot catch all of them.

The numbers therefore mean different things:

| Number | Fixed node counts | Automatic node counts |
|---|---|---|
| `ErrorEstimate()` | Sum over dimensions of the larger of the last two coefficients | The larger of the sum of the last coefficients and the largest error at the check points |
| `ErrorEstimatePerDim()` | The terms of that sum | The same coefficients as for fixed counts. They need not add up to `ErrorEstimate()` |

### Computing Coefficients via DCT-II

ChebyshevSharp uses **Type I Chebyshev nodes** (roots of $T_n$ [1, Ch. 3]), stored in ascending order:

$$
t_i = -\cos\left(\frac{(2i + 1)\pi}{2n}\right), \quad i = 0, \ldots, n-1
$$

From the values at these $n$ nodes, the **Discrete Cosine Transform (DCT-II)** gives the coefficients $\hat{c}_k$ of the interpolant, exact up to rounding [1, Ch. 3].

**Why DCT-II works.** The connection comes from the orthogonality of Chebyshev polynomials. Evaluating $T_k(t_i)$ at the Type I nodes and exploiting the identity $T_k(\cos\theta) = \cos(k\theta)$ turns the coefficient formula into a discrete cosine sum -- precisely the DCT-II. The computation runs in $O(n \log n)$ via FFT.

In practice, the implementation:

1. **Reverses** the values, because the DCT expects descending (cosine) order.
2. **Scales** the cosine sums by $2/n$.
3. **Halves** the first coefficient, so that the interpolant is $p_n(x) = \sum_{k=0}^{n-1} \hat{c}_k T_k(x)$.

ChebyshevSharp uses an FFT-based DCT-II (via MathNet Numerics Fourier transform) for $n > 32$ nodes, falling back to a direct $O(n^2)$ summation for small $n$ where FFT overhead would dominate.

## Multi-Dimensional Error

For an interpolant of $d$ inputs with $n_j$ nodes in input $j$, the error estimate generalizes as follows:

1. **Extract 1-D slices.** For each dimension $j$, fix all other indices and extract every 1-D slice of the tensor along dimension $j$.
2. **Compute per-slice error.** For each slice, compute the Chebyshev coefficients via DCT-II and take the larger magnitude of the last two coefficients, $\max(|c_{n_j - 2}|, |c_{n_j - 1}|)$. One of the two is zero for an even or odd function, so the larger one is used. The constant term $c_0$ is not counted.
3. **Maximize over slices.** Take the maximum across all slices for dimension $j$. This worst-case slice represents the hardest-to-approximate 1-D cross-section of the function along that axis.
4. **Sum across dimensions.** The total error estimate is the sum of per-dimension maxima:

$$
\hat{E} = \sum_{j=1}^{d} \max_{\text{slices along } j} \max(|c_{n_j - 2}|, |c_{n_j - 1}|)
$$

**Why sum across dimensions?** ChebyshevSharp evaluates a multi-dimensional interpolant via *dimensional decomposition* -- contracting one axis at a time ([2]; see also [Multi-Dimensional Extension](concepts.md#multi-dimensional-extension)). At each contraction step, the 1-D interpolation error for that dimension is injected into the remaining computation. These errors can add up, so the estimate adds them too. The sum is still a heuristic: each term is an estimate and can be too low.

> **Note: Not a tight bound.**
> $\hat{E}$ can be too low, as above. For well-resolved functions it is often too high because: (a) the worst-case slice rarely coincides across all other index combinations, and (b) errors from different dimensions tend to partially cancel rather than align. The estimate is best used as an order-of-magnitude indicator, not as a precise bound.

## ChebyshevSpline Error Estimation

For `ChebyshevSpline`, `ErrorEstimate()` returns the **maximum** error estimate across all pieces:

```csharp
using ChebyshevSharp;

double absFunc(double[] x) => Math.Abs(x[0]);

var spline = new ChebyshevSpline(
    function: absFunc,
    domain: new[] { new[] { -1.0, 1.0 } },
    nNodes: new[] { 15 },
    knots: new[] { new[] { 0.0 } }  // knot at the kink
);
spline.Build();
Console.WriteLine($"Spline error estimate: {spline.ErrorEstimate():E2}");
```

Each piece is an independent `ChebyshevApproximation` on a smooth sub-interval. The piece with the largest error estimate determines the overall estimate, since that piece limits the accuracy of the full spline.

## ChebyshevSlider Error Estimation

`ChebyshevSlider` also supports `ErrorEstimate()`. The slider error is the **sum** of the error estimates from each individual slide:

```csharp
using ChebyshevSharp;

double f(double[] x)
{
    return Math.Sin(x[0]) + Math.Sin(x[1]) + Math.Sin(x[2]);
}

var slider = new ChebyshevSlider(
    function: f,
    domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    nNodes: new[] { 11, 11, 11 },
    partition: new[] { new[] { 0 }, new[] { 1 }, new[] { 2 } },
    pivotPoint: new[] { 0.0, 0.0, 0.0 }
);
slider.Build();
Console.WriteLine($"Slider error estimate: {slider.ErrorEstimate():E2}");
```

> **Warning: Cross-group interaction error.**
> The slider error estimate captures **per-slide interpolation error only** -- the error from approximating each slide's low-dimensional function with Chebyshev polynomials. Error from the additive sliding *decomposition itself* (i.e., the cross-group coupling that the sliding formula ignores) is **not** included. More nodes do not reduce it. Always [validate the partition](slider.md#validate-the-partition) with test points.

## Convergence Example

As the number of nodes increases, the error estimate should decrease -- rapidly for smooth functions. This example demonstrates spectral convergence for a 1-D function:

```csharp
using ChebyshevSharp;

double f(double[] x) => Math.Sin(x[0]);

for (int n = 5; n <= 30; n += 5)
{
    var cheb = new ChebyshevApproximation(f, new[] { new[] { -1.0, 1.0 } }, new[] { n });
    cheb.Build();
    Console.WriteLine($"n={n,2}: ErrorEstimate = {cheb.ErrorEstimate():E2}");
}
```

It prints:

```text
n= 5: ErrorEstimate = 3.91E-002
n=10: ErrorEstimate = 1.05E-008
n=15: ErrorEstimate = 3.86E-014
n=20: ErrorEstimate = 4.33E-016
```

and stays near `1E-16` from there, which is the limit of double precision. The true largest
errors for the first three are `5E-04`, `5E-11` and `8E-16`.

For a function that converges slowly the estimate can be too low. For $1/(1+25x^2)$ with 20
nodes it is `0.006`, while the true error is `0.038`.

## ChebyshevTT Error Estimation

`ChebyshevTT` also supports `ErrorEstimate()`. For each dimension $k$ it takes the full tensor's coefficients at index $n_k - 1$ and at index $n_k - 2$, computes the root sum of squares of each set, and keeps the larger. The estimate is the sum over dimensions. It is computed from the cores without forming the full tensor, and it scales with the function.

```csharp
double g(double[] x) =>
    Math.Sin(x[0]) + Math.Sin(x[1]) + Math.Sin(x[2]) + Math.Sin(x[3]) + Math.Sin(x[4]);

double[][] domain =
{
    new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 },
    new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }
};
int[] nNodes = { 11, 11, 11, 11, 11 };

var tt = new ChebyshevTT(g, domain, nNodes, maxRank: 15);
tt.Build(seed: 42);
Console.WriteLine($"TT error estimate: {tt.ErrorEstimate():E2}");
```

> **Note:** The TT error estimate measures trailing coefficient magnitude.
> It does not capture TT rank truncation error, TT-Cross sampling error, or
> derivative error. Adaptive rank selection helps control
> the sampled tensor approximation, but it is still a diagnostic rather than a
> proof of accuracy.

> **Validation tip:** Treat the TT estimate as a diagnostic, not proof of
> accuracy. It can also be optimistic if the node grid aliases unresolved
> high-frequency structure, and it is separate from TT-Cross convergence
> checks. For production TT models, validate on held-out points from the
> original function.

## Class Support

| Class | How `ErrorEstimate()` Works |
|-------|---------------------------|
| `ChebyshevApproximation` | Per-dimension DCT-II of 1-D slices; maximize over slices per dimension; sum across dimensions. |
| `ChebyshevSpline` | Computes `ErrorEstimate()` for each piece; returns the **maximum** across all pieces. |
| `ChebyshevSlider` | Computes `ErrorEstimate()` for each slide; returns the **sum** across all slides. Does not capture decomposition error. |
| `ChebyshevTT` | Root sum of squares of the trailing coefficients per dimension; sum across dimensions. Does not capture TT rank truncation error. |

## References

1. Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.* SIAM.
2. Berrut, J.-P. & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation." *SIAM Review* 46(3):501--517.

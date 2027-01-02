---
title: Adaptive Refinement
---

# Adaptive Refinement

ChebyshevSharp provides adaptive-refinement APIs for selecting piecewise knots
and per-dimension node counts.

For smooth dense-grid interpolation, start with
[Error-Driven Construction](error-driven-construction.md). It describes the
`ChebyshevApproximation` auto-node loop controlled by `errorThreshold`, `maxN`,
and nullable entries in `nNodes`.

## ChebyshevSpline.AutoKnots

`AutoKnots` scans each dimension along several lines, places knots at the kinks it
finds, and builds the `ChebyshevSpline`. A kink is a spike in the second difference.
Each spike is narrowed down by scanning again around it, so the knot lands on the
kink, not on the nearest scan point. It is a heuristic, not a proof that every
non-smooth point has been found.

```csharp
double F(double[] p) => Math.Abs(p[0]);
var sp = ChebyshevSpline.AutoKnots(F,
    new[] { new[] { -1.0, 1.0 } },
    new[] { 16 });
// Discovers a knot near x=0; the resulting Spline has 2 pieces.
```

Tuning parameters: `thresholdFactor` (default 5.0), `maxKnotsPerDim` (default
5), and `nScanPoints` (default 200). Set `maxKnotsPerDim: 0` to disable
auto-knot insertion and build a single-piece spline. Always inspect
`sp.Knots` and validate held-out points after using the scan.

### Chebfun edge detection vs `AutoKnots`

`AutoKnots` is ChebyshevSharp's automatic kink detector -- the analogue of Chebfun's *splitting* mode. The tools map onto each other:

| Chebfun | ChebyshevSharp |
| --- | --- |
| exact rootfinding for `abs`/`min`/`max`/`sign` (a corner placed at a root of $f$) | declare the location with [`WithSpecialPoints`](special-points.md) |
| automatic edge detection (`splitting on`) | `AutoKnots` |
| piecewise representation (smooth pieces joined at breakpoints) | `ChebyshevSpline` |

Like Chebfun's `detectedge`, `AutoKnots` narrows down each candidate until rounding hides it. It is the simpler tool, with limits worth knowing:

- **Kinks that move get no knot.** Knots split a dimension at a fixed value. The kink in `max(x + y, 0)` depends on both inputs. Use a change of variables, such as spot divided by strike.
- **A kink must show on two lines.** With two or more inputs there are five scan lines per dimension, and a kink has to appear in the same place on at least two of them.
- **Weak kinks can be missed.** Lower `thresholdFactor` to catch kinks that are small next to the function's own curvature. Raise it for noisy functions.
- **Sharp but smooth bends can get a knot.** That costs some nodes but does no harm to accuracy.

For a *known* kink (a strike, a barrier, an exercise boundary already located by root-finding), prefer declaring it with `WithSpecialPoints` -- exact and cheap -- over relying on the scan. Reference: Pachón, R., Platte, R. B. & Trefethen, L. N. (2010), "Piecewise smooth chebfuns," *IMA J. Numer. Anal.* 30, 898--916, and the Chebfun guide on `splitting on`.

## SobolIndices

`SobolIndices()` tells you which inputs drive the variance of the output. It uses the coefficients of
the model, so it needs no random sampling and no further calls to your function. The dense, spline and
tensor-train classes have it.

```csharp
var model = new ChebyshevApproximation(
    x => x[0] * x[1] + 0.5 * x[2],
    [[-1, 1], [-1, 1], [-1, 1]],
    [5, 5, 5]);
model.Build();

SobolResult s = model.SobolIndices();
// Rounded:
// FirstOrder  0.000, 0.000, 0.429
// TotalOrder  0.571, 0.571, 0.429
// Variance    0.194
```

- `FirstOrder[i]` is the share of the variance that input `i` causes alone.
- `TotalOrder[i]` also counts everything that input `i` does together with others.
- `Variance` is the variance of the output. It is zero for a constant function, and then all indices are zero.

Inputs 0 and 1 act only through their product, so their first-order indices are zero although
they carry 57% of the variance. Use the total-order index to decide whether an input matters.

### Use your own input distributions

By default every input is uniform on its domain, so a wider domain gives an input more weight. If you
know how your inputs vary, pass one `InputDistribution` per dimension. `null` keeps an input uniform.
An `InputDistribution` holds two functions, the cumulative distribution and its inverse. Most continuous
distributions in `MathNet.Numerics`, which is installed with ChebyshevSharp, have both:

```csharp
using MathNet.Numerics.Distributions;

var normal = new Normal(0, 0.2);
var input = new InputDistribution(normal.CumulativeDistribution, normal.InverseCumulativeDistribution);

SobolResult s = model.SobolIndices([input, null, null]);
// Rounded:
// FirstOrder  0.000, 0.000, 0.862
// TotalOrder  0.138, 0.138, 0.862
// Variance    0.097
```

- The inputs are independent. Correlated inputs are not supported.
- Use continuous distributions.
- Each distribution is conditioned on the domain, because the model knows nothing outside it.
  Build the model on a domain that covers the values you expect.
- A domain far in the upper tail, such as 6 or more standard deviations above the mean, raises an
  error, because the cumulative distribution is too close to 1 there. Pass the distribution of the
  input given that it lies in the domain. The lower tail has no such limit. A spline piece that far
  out loses accuracy without an error when the rest of the domain is not in the tail.

Knots do not change the result, because they do not change the input distributions.

### How it works

The coefficients of each input are moved to polynomials that are orthonormal under its distribution.
The variance is then the sum of the squares of all coefficients except the constant one. The
first-order index of an input (Sobol 2001) takes the terms that contain only this input. The
total-order index (Homma and Saltelli 1996) takes all terms that contain it. A spline also counts the
differences between its pieces. A tensor train works on its cores and never forms the full grid.

## ChebyshevTT.WithAutoOrder + Reorder

TT rank depends on dimension order: inputs that interact should sit next to each other. `WithAutoOrder` builds your order, then moves one dimension at a time through every position and keeps the order with the smallest ranks (*sifting*, Rudell 1993). That search runs on the finished model and never calls your function. Finally it builds the best order it found.

- **Accuracy comes first.** A build that met `tolerance` always beats one that did not. Ranks only decide between builds that both met it. If neither did, you get the one with the smaller residual, and `BuildWarning` is set.
- **Cost.** Two full builds at most. If your order misses `tolerance`, there is also one with at
  most four nodes per dimension and a higher rank limit. It is usually cheaper than a full
  build, but can cost twice as much when your grid is already that small.
- **Limits.** The search is a heuristic, so a better order can exist. If your order misses
  `tolerance`, the search can fail on eight or more inputs that all interact. When you
  know which inputs interact, put them next to each other yourself.
- `nTrials` is the maximum number of passes. The search stops when a pass finds nothing better.

```csharp
double F(double[] p) => Math.Sin(p[0] * p[2]) + Math.Cos(p[1]);
var tt = ChebyshevTT.WithAutoOrder(F,
    new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    new[] { 16, 16, 16 },
    nTrials: 5);
Console.WriteLine($"DimOrder: [{string.Join(", ", tt.DimOrder)}]");
// Points, dimension indices, Domain and NNodes keep your order. Only DimOrder shows how the cores are stored.
double v = tt.Eval(new[] { 0.3, -0.4, 0.5 });

// Manual realignment to a different permutation:
var realigned = tt.Reorder(new[] { 1, 2, 0 }, maxRank: 16, tolerance: 1e-10);
```

Binary algebra (`+`, `-`) between TTs requires matching `DimOrder`; call `Reorder` on one operand first if they differ.

## References

- Rudell, R. (1993). "Dynamic Variable Ordering for Ordered Binary Decision Diagrams." *ICCAD*, 42--47.
- Sobol, I. M. (2001). "Global Sensitivity Indices for Nonlinear Mathematical Models and Their Monte Carlo Estimates." (first-order/main-effect index)
- Homma, T. & Saltelli, A. (1996). "Importance Measures in Global Sensitivity Analysis of Nonlinear Models." *Reliability Engineering & System Safety* 52(1):1--17. (total-order/total-effect index)
- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.* SIAM.

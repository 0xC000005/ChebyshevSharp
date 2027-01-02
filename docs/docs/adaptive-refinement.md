---
title: Adaptive Refinement
---

# Adaptive Refinement

Three tools for a model that needs too many nodes or too high a rank:

- **Find kinks**: [`AutoKnots`](#chebyshevsplineautoknots), for [splines](spline.md)
- **Measure input effects**: [`SobolIndices`](#sobolindices)
- **Reorder inputs**: [`WithAutoOrder` and `Reorder`](#chebyshevttwithautoorder--reorder), for [tensor trains](tensor-train.md)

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

For a *known* kink (a strike, a barrier, an exercise boundary already located by root-finding), prefer declaring it with `WithSpecialPoints` -- exact and cheap -- over relying on the scan. For the method behind Chebfun's splitting, see [1].

## SobolIndices

Variance decomposition from spectral Chebyshev coefficients. No Monte Carlo, no extra evaluations beyond what's already in `TensorValues`.
The reported variance uses independent Chebyshev inputs. On each normalized axis, X = cos(U) for U uniform on [0, π]. A spline chooses each interval in proportion to its length and uses this law locally. Adding knots can change the input distribution. These inputs fall near the edges of the domain more often than uniform ones, and they do not follow your market data.

```csharp
double F(double[] p) => p[0] * p[1] + 0.5 * p[2];
var ap = new ChebyshevApproximation(
    function: F,
    domain: new[]
    {
        new[] { -1.0, 1.0 },
        new[] { -1.0, 1.0 },
        new[] { -1.0, 1.0 }
    },
    nNodes: new[] { 5, 5, 5 });
ap.Build();
SobolResult s = ap.SobolIndices();
Console.WriteLine(string.Join(", ", s.FirstOrder.Select(v => v.ToString("F3")))); // 0.000, 0.000, 0.333
Console.WriteLine(string.Join(", ", s.TotalOrder.Select(v => v.ToString("F3")))); // 0.667, 0.667, 0.333
Console.WriteLine(s.Variance.ToString("F3")); // 0.375
```

<figure>

![Bars for x, y and z. x and y each have a total of 0.67, all of it together with another input. z has 0.33, all on its own.](../images/sobol-light.svg)
![Bars for x, y and z. x and y each have a total of 0.67, all of it together with another input. z has 0.33, all on its own.](../images/sobol-dark.svg)

<figcaption>Figure 1. Shares of the variance of xy + 0.5z. Alone, x and y explain nothing. Together they explain two thirds, and both totals count it.</figcaption>
</figure>

`s.Variance == 0` or a value at the documented numerical noise floor indicates a constant function; the indices are zero and meaningless. For `ChebyshevSpline`, indices are computed from the full piecewise expansion, combining within-piece Chebyshev variance, between-piece mean variance, and interactions between interval membership and local Chebyshev modes.

For a Chebyshev expansion, with $t_j$ for input $j$ scaled to $[-1, 1]$,

$$
f(x) = \sum_{\alpha} c_\alpha \prod_{j=1}^{d} T_{\alpha_j}(t_j),
$$

the variance under the Chebyshev weight is a sum over all non-constant terms:

$$
V = \sum_{\alpha \ne 0} E_\alpha,
\qquad
E_\alpha = \frac{c_\alpha^2}{2^{s(\alpha)}},
$$

where $s(\alpha)$ counts the nonzero degrees in $\alpha$.

- **First-order index** $S_j$ [2]: the sum of $E_\alpha$ over terms where only $\alpha_j$ is nonzero, divided by $V$.
- **Total-order index** $S_{T_j}$ [3]: the sum of $E_\alpha$ over all terms with $\alpha_j>0$, divided by $V$.

So $S_j \le S_{T_j}$, and the gap is the share of the variance from interactions that involve input $j$. `ChebyshevTT.SobolIndices()` computes the same quantities by contracting TT coefficient cores, avoiding dense coefficient materialization.

## ChebyshevTT.WithAutoOrder + Reorder

TT rank depends on dimension order: inputs that interact should sit next to each other. `WithAutoOrder` builds your order, then moves one dimension at a time through every position and keeps the order with the smallest ranks (*sifting* [4]). That search runs on the finished model and never calls your function. Finally it builds the best order it found.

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

Another order can need larger ranks. If `maxRank` is too small for it, the result loses
accuracy and its `BuildWarning` is set.

Binary algebra (`+`, `-`) between TTs requires matching `DimOrder`; call `Reorder` on one operand first if they differ.

## References

1. Pachón, R., Platte, R. B. & Trefethen, L. N. (2010). "Piecewise-Smooth Chebfuns." *IMA Journal of Numerical Analysis* 30(4):898--916.
2. Sobol, I. M. (2001). "Global Sensitivity Indices for Nonlinear Mathematical Models and Their Monte Carlo Estimates." *Mathematics and Computers in Simulation* 55(1--3):271--280.
3. Homma, T. & Saltelli, A. (1996). "Importance Measures in Global Sensitivity Analysis of Nonlinear Models." *Reliability Engineering & System Safety* 52(1):1--17.
4. Rudell, R. (1993). "Dynamic Variable Ordering for Ordered Binary Decision Diagrams." *ICCAD*, 42--47.

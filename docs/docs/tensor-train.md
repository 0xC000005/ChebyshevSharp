---
title: Tensor Train Interpolation
---

# Tensor Train Interpolation

The **Tensor Train (TT)** format represents a high-dimensional Chebyshev tensor as a chain of small 3-index cores. When the sampled tensor has low numerical rank, storage drops from $O(n^d)$ to about $O(d \cdot n \cdot r^2)$, where $r$ is a typical TT rank. The default `Build(method: "cross")` path samples adaptively so it can avoid the full $n^d$ grid; `svd`, `FromValues`, and `ToDense()` are dense-grid paths for intentionally small tensors.

Jump to [Quick Start](#quick-start), [Choosing Parameters](#choosing-parameters) or [Troubleshooting](#troubleshooting).

## Motivation

Consider a 5D Black-Scholes pricer $V(S, K, T, \sigma, r)$ with 11 nodes per dimension. A full tensor grid requires $11^5 = 161{,}051$ function evaluations and stores the same number of coefficients. With 7 dimensions the grid has about 19 million values, and with 9 more than 2 billion.

The TT decomposition represents the sampled tensor as a chain of 3-index cores:

$$
\begin{aligned}
A[i_1, \ldots, i_d] = \sum_{\alpha_0, \ldots, \alpha_d}
& G_1[\alpha_0, i_1, \alpha_1] \\
& \cdot G_2[\alpha_1, i_2, \alpha_2] \cdots \\
& \cdot G_d[\alpha_{d-1}, i_d, \alpha_d]
\end{aligned}
$$

where each core $G_k$ has shape $(r_{k-1}, n_k, r_k)$ with $r_0 = r_d = 1$. The integers $r_1, \ldots, r_{d-1}$ are the **TT ranks**, which control both approximation quality and cost. Smooth finance examples often work with moderate ranks, but rank is a property of the sampled function and node grid, not a guarantee from the API. Validate held-out points before relying on a rank choice.

The total storage is $\sum_k r_{k-1} \cdot n_k \cdot r_k$, which is linear in $d$ when ranks stay bounded. For five dimensions, 11 nodes and a rank cap of 15, it is at most 6,347 numbers instead of 161,051, about 25 times fewer. (The first and last ranks cannot exceed 11.)

### Mental model

Think of each TT core as a local lookup table for one dimension plus two small
rank links to its neighbors:

```text
        rank r1        rank r2                 rank r(d-1)
[1 x n1 x r1] -- [r1 x n2 x r2] -- ... -- [r(d-1) x nd x 1]
      G1                 G2                            Gd
```

Evaluation builds the Chebyshev basis vector for each physical coordinate,
contracts it into the matching core, then multiplies the resulting small matrices
from left to right. Low rank means that the function's cross-variable structure
can pass through those rank links without materializing the full tensor grid.

<figure>

![Two chains of four inputs. In the order x, y, z, w the ranks are 2, 1, 2 and the model stores 64 numbers. In the order x, z, y, w the ranks are 2, 4, 2 and it stores 160.](../images/tt-order-light.svg)
![Two chains of four inputs. In the order x, y, z, w the ranks are 2, 1, 2 and the model stores 64 numbers. In the order x, z, y, w the ranks are 2, 4, 2 and it stores 160.](../images/tt-order-dark.svg)

<figcaption>Figure 1. The function is (1 + xy)(1 + zw), with 8 nodes per input. The lines between two inputs show the rank. Keep partners together and little has to pass through the middle.</figcaption>
</figure>

### Additive 3D example

For the same additive function:

$$
f(x_1, x_2, x_3) = \sin(x_1) + \cos(x_2) + \tan(x_3)
$$

Tensor Train starts from a different mental object than Slider. Slider builds
separate slices through a pivot. TT behaves as if there were one full Chebyshev
value tensor, then stores that tensor in compressed chain form.

With Chebyshev nodes $x_{1,i}$, $x_{2,j}$, and $x_{3,k}$, the dense sampled
tensor would be:

$$
A[i,j,k] = f(x_{1,i}, x_{2,j}, x_{3,k})
$$

With 20 nodes per dimension, that dense tensor has shape `20 x 20 x 20` and
contains 8,000 values. TT replaces that block with three linked cores:

```text
G1 has shape [1,  n1, r1]
G2 has shape [r1, n2, r2]
G3 has shape [r2, n3, 1]
```

An entry of the sampled tensor is reconstructed by multiplying through the
chain:

$$
A[i,j,k] \approx G_1[:,i,:]\,G_2[:,j,:]\,G_3[:,k,:]
$$

The ranks $r_1$ and $r_2$ are the information channels between dimensions. For
an additive function such as `sin(x1) + cos(x2) + tan(x3)`, the ranks can stay
small. For a coupled function such as `sin(x1 * x2) + tan(x3)`, TT can still
represent the `x1`-`x2` interaction by using a larger rank between the first two
parts of the chain.

There are two ways to get the decomposition:

```text
TT-SVD:
  Build the full Chebyshev tensor A first.
  Compress A into TT cores with sequential SVDs.
  Use only when the full tensor is intentionally small.

TT-Cross:
  Do not build the full tensor.
  Sample selected Chebyshev grid points.
  Adaptively discover TT cores from those samples.
  Use this for high-dimensional builds.
```

After fitting, evaluating at a physical point $(a,b,c)$ works as:

```text
1. Build Chebyshev basis vectors T(a), T(b), T(c).
2. Contract T(a) into G1 to get a small matrix M1.
3. Contract T(b) into G2 to get a small matrix M2.
4. Contract T(c) into G3 to get a small matrix M3.
5. Multiply M1 * M2 * M3 to get the scalar interpolated value.
```

So Slider evaluates by adding pivot-corrected slide values, while TT evaluates
by contracting a compressed tensor chain. Slider is best when you can defend the
partition; TT is best when cross-variable interactions matter and the numerical
TT ranks remain moderate.

## When to Use ChebyshevTT

See [Which Class Should I Use?](which-class.md) for the full comparison.

`ChebyshevTT` fills the gap between `ChebyshevApproximation` (limited to ~5D by the curse of dimensionality) and `ChebyshevSlider` (requires near-separability). It handles general cross-variable coupling, with accuracy that depends on the TT rank as well as the node counts.

## Build Methods

`ChebyshevTT.Build(method: ...)` supports two build paths:

### TT-Cross (default)

TT-Cross builds the TT decomposition from a subset of function evaluations using alternating left-to-right and right-to-left sweeps with **maxvol pivoting** [1]. At each sweep, it:

1. Assembles a cross-section matrix from the function at selected grid index combinations
2. Computes a truncated SVD to determine the adaptive rank
3. Applies the maxvol algorithm to select the most informative rows (pivot indices)
4. Updates the TT core and index sets for the next mode

TT-Cross samples the first coordinate of each initial right index set without
replacement to keep the columns distinct. After a full sweep, the point with
the largest sampled residual supplies a candidate column for the next sweep
at each bond below its rank cap. This can recover a missing direction.

Both sweep directions use a relative singular value cutoff of
`min(1e-12, tolerance)`, subject to the rank cap. This keeps a fixed
cutoff from discarding weak interactions above a tight target.
Rectangular factorizations use thin QR followed by SVD of the small
square factor. Tightening the tolerance cannot recover information
already lost to floating-point rounding.

Every half-sweep scores candidates on the same points. Grids with at most
64 entries are checked exhaustively. On larger grids, 32 distinct random points
guide selection and enrichment. Another 32 points outside that set check a fit
that meets the tolerance. If it fails there, those points join the first set,
32 new ones replace them and the sweeps go on. Either set can overlap sampled
fibers. These checks need at most 64 extra function calls, plus 32 for each
rejected fit.

A fit that passes is then compared with every value sampled so far, which needs
no new calls. If it disagrees, the point with the largest error joins the first
set and the sweeps go on.

Inspect `tt.CrossDiagnostics` after a cross build. The residual is the L2 norm of the error
divided by the L2 norm of the function on the check set, or the absolute L2
error when that denominator is zero. It measures the selected value cores
before the coefficient transform. The stop reason is one of the following.

- `tolerance` means all applicable grid checks passed.
- `verification_failed` means the second sample or the values sampled by the sweeps
  rejected an apparent success and no sweeps were left.
- `stagnation` means three checks without a 10% improvement while the best
  error was below 0.001.
- `sweep_limit` means the sweep budget ran out.

A pass is not proof. The checks can miss an error that sits in a few grid points, which is
common for functions with kinks. For `max(x + y + z - 0.5, 0)` on 9 nodes per dimension,
33 of 100 seeds passed at a tolerance of 1e-8 with errors above 1e-6.

The best candidate is retained even when its improvement is below 10%.
Check the fit on separate physical inputs before relying on it off the grid.

**Complexity:** TT-Cross targets about $O(d \cdot n \cdot r^2)$ function evaluations for bounded rank, where $d$ is the number of dimensions, $n$ is the typical node count, and $r$ is the TT rank. The exact count depends on ranks, sweeps, cache reuse, seed, and stopping behavior.

### TT-SVD

TT-SVD evaluates the function on the full tensor grid, then decomposes it via
sequential truncated SVD [2]. This is deterministic and gives a
Frobenius-controlled low-rank approximation to the sampled tensor, but it
requires $\prod_i n_i$ function evaluations and dense storage during the build.
Use TT-SVD only when the full grid is feasible and you need a deterministic
reference. `tt.BuildWarning` is set when `maxRank` is too small for `tolerance`.

> **Dense-grid guard.**
> TT-Cross is the production path for high-dimensional tensors. TT-SVD, `FromValues`, and `ToDense()` intentionally validate dense element counts and byte sizes before allocation. A shape such as 35 nodes in 7 dimensions is a reasonable TT-Cross target but an invalid dense materialization target; ChebyshevSharp throws a clear overflow error instead of wrapping fixed-width products or attempting an impossible allocation.

## Quick Start

```csharp
using ChebyshevSharp;

// 5D smooth pricing-style model: V(S, K, T, sigma, r)
double SmoothValue(double[] x)
{
    double S = x[0], K = x[1], T = x[2], sigma = x[3], r = x[4];
    double moneyness = (S - K) / 20.0;
    double softPayoff = Math.Log(1.0 + Math.Exp(moneyness));
    return Math.Exp(-r * T) * softPayoff * (1.0 + 0.1 * sigma * S / K);
}

var tt = new ChebyshevTT(
    function: SmoothValue,
    domain: new[] {
        new[] { 80.0, 120.0 },   // Spot
        new[] { 90.0, 110.0 },   // Strike
        new[] { 0.25, 1.0 },     // Maturity
        new[] { 0.15, 0.35 },    // Volatility
        new[] { 0.01, 0.08 }     // Rate
    },
    nNodes: new[] { 11, 11, 11, 11, 11 },
    maxRank: 15,
    tolerance: 1e-6,
    maxSweeps: 10
);

// Build with TT-Cross (default)
tt.Build(seed: 42);

double[] point = [100.0, 100.0, 0.5, 0.25, 0.05];
double exact = SmoothValue(point);
double approx = tt.Eval(point);

Console.WriteLine($"f(point) = {approx:F8}");
Console.WriteLine($"exact    = {exact:F8}");
Console.WriteLine($"abs err  = {Math.Abs(approx - exact):E2}");
Console.WriteLine($"TT ranks = [{string.Join(", ", tt.TtRanks)}]");
Console.WriteLine($"evals    = {tt.TotalBuildEvals:N0}");
Console.WriteLine($"storage  = {tt.CompressionRatio:F1}x compression");
Console.WriteLine($"stopped  = {tt.CrossDiagnostics!.StopReason}");
```

It prints:

```text
f(point) = 0.69293415
exact    = 0.69293415
abs err  = 7.66E-015
TT ranks = [1, 9, 2, 9, 5, 1]
evals    = 2,483
storage  = 154.1x compression
stopped  = tolerance
```

Ranks, error and evaluation count depend on the function, seed, node counts and rank cap.

Read the first run as a diagnostic, not a certificate. Useful signs are ranks
well below `maxRank`, held-out errors that match your tolerance requirements, and
stable results when you retry a few seeds. A rank vector pinned near
`maxRank` or seed-sensitive validation error means the model is not yet tuned.

### Using TT-SVD

For small problems where you want deterministic reference results:

```csharp
// 3D function -- small enough for full tensor
var ttSvd = new ChebyshevTT(
    function: x => Math.Sin(x[0]) + Math.Sin(x[1]) + Math.Sin(x[2]),
    domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    nNodes: new[] { 11, 11, 11 },
    maxRank: 5
);
ttSvd.Build(method: "svd");
```

TT-SVD is deterministic (no random seed), so it produces identical results for
the same platform and numerical libraries up to floating-point linear-algebra
differences. This makes it useful for small-grid reference builds and regression
tests.

### Validate a TT-Cross build

Always test a TT-Cross model on points that were not part of the adaptive build.
This checks the combined effect of node count, rank cap, seed, and tolerance:

```csharp
double maxRel = 0.0;
var rng = new Random(123);

for (int i = 0; i < 100; i++)
{
    double[] p = new double[5];
    for (int d = 0; d < 5; d++)
    {
        double lo = tt.Domain[d][0], hi = tt.Domain[d][1];
        p[d] = lo + (hi - lo) * rng.NextDouble();
    }

    double exact = SmoothValue(p);
    double approx = tt.Eval(p);
    if (Math.Abs(exact) > 1e-12)
        maxRel = Math.Max(maxRel, Math.Abs(approx - exact) / Math.Abs(exact));
}

Console.WriteLine($"held-out max relative error = {maxRel:E2}");
```

Use this validation loop as the acceptance gate:

1. Fix a seed while tuning so changes are comparable.
2. Check held-out value error on physical points, not only grid-index checks.
3. Inspect `TtRanks`; ranks at or near `maxRank` usually mean the cap is active.
4. Increase `nNodes` only when node resolution is the bottleneck. If error does
   not improve, rank or sampling is likely the limiting factor.
5. Retry several seeds before publishing a TT-Cross model whose error is close to
   the acceptance threshold.

## Evaluation

### Single point

```csharp
double value = tt.Eval(new[] { 100.0, 100.0, 0.5, 0.25, 0.05 });
```

Evaluation contracts the Chebyshev polynomial basis vectors $T_0(x), T_1(x), \ldots, T_{n-1}(x)$ against each coefficient core in sequence. Cost: $O(d \cdot n \cdot r^2)$ per point.

### Batch evaluation

```csharp
double[][] points =
{
    new[] { 100.0, 100.0, 0.5, 0.25, 0.05 },
    new[] { 110.0, 95.0, 0.75, 0.3, 0.02 }
};

double[] values = tt.EvalBatch(points);
double[] deltas = tt.EvalBatch(points, new[] { 1, 0, 0, 0, 0 });
```

Without a list of orders, `EvalBatch` takes about as long as calling `Eval` in a loop.

To get several derivatives at many points, pass a list of orders. The result has one row per point
and one entry per order:

```csharp
double[][] table = tt.EvalBatch(points, new[]
{
    new[] { 0, 0, 0, 0, 0 },  // Price
    new[] { 1, 0, 0, 0, 0 },  // Delta
    new[] { 0, 0, 0, 1, 0 },  // Vega
});
double secondVega = table[1][2];
```

Ask for everything in one call. A tensor train is a chain of small cores, one per dimension. A
derivative in one dimension changes one core, so the products to its left and right are computed
once per point and shared by all the orders. Microseconds per point, for 2,000 points and 11 nodes
per dimension:

| Dimensions | Largest rank | Value only | Value and all first derivatives, one call per order | In one call |
|---|---|---|---|---|
| 5 | 12 | 1.0 | 6.4 | 2.1 |
| 10 | 12 | 2.4 | 29 | 5.2 |
| 20 | 11 | 4.5 | 110 | 11 |

The timings are from one machine. `EvalMulti` shares the work at a single point in the same way.

- Entries follow your list and your dimension order, also after `Reorder`.
- Second derivatives in one dimension share the work too. A mixed derivative shares only the part of
  the chain outside its dimensions.
- The answers are the same as from separate calls. Sharing makes them faster, not more accurate.

### Derivatives

```csharp
// One derivative
double vega = tt.Eval(new[] { 100.0, 100.0, 0.5, 0.25, 0.05 }, new[] { 0, 0, 0, 1, 0 });

// Several at the same point
double[] results = tt.EvalMulti(
    new[] { 100.0, 100.0, 0.5, 0.25, 0.05 },
    new[] {
        new[] { 0, 0, 0, 0, 0 },  // Price
        new[] { 1, 0, 0, 0, 0 },  // Delta (dV/dS)
        new[] { 2, 0, 0, 0, 0 },  // Gamma (d²V/dS²)
        new[] { 0, 0, 0, 1, 0 },  // Vega  (dV/dsigma)
        new[] { 0, 0, 0, 0, 1 },  // Rho   (dV/dr)
    }
);
```

Both differentiate the Chebyshev basis in each dimension and contract it
with the stored cores. No step size is involved, and the endpoints of the domain
need no special handling. The maximum derivative order per dimension is 2.

> **Exact for the interpolant, not for your function.**
> The result is the derivative of the fitted polynomial. Errors from too few
> nodes, rank truncation or TT-Cross sampling are amplified by differentiation.
> Validate Greeks against analytical formulas or held-out checks when
> derivative accuracy matters.

## Error Estimation

```csharp
double error = tt.ErrorEstimate();
```

The estimate measures the last two Chebyshev coefficients along each dimension and sums over
dimensions. See [Error Estimation](error-estimation.md#chebyshevtt-error-estimation).

Like the other classes, the result is cached after the first call.

> **Diagnostic scope.**
> `ErrorEstimate()` checks trailing coefficient magnitude. It does not
> include TT-Cross sampling error, rank truncation error, or derivative
> error. Use it with held-out validation points.

## Serialization

```csharp
// Save to JSON
tt.Save("tt_model.json");

// Load without the original function
var loaded = ChebyshevTT.Load("tt_model.json");
double val = loaded.Eval(new[] { 100.0, 100.0, 0.5, 0.25, 0.05 });
```

The serialized file contains all coefficient cores, TT ranks, domain, node counts, and build metadata. The original function is not saved. Loaded objects can evaluate, compute derivatives, and estimate errors immediately.

## Properties

| Property | Description |
|----------|-------------|
| `NumDimensions` | Number of input dimensions |
| `Built` | Whether the model has been built, loaded, or made from values or other models |
| `Domain` | Bounds $[a_d, b_d]$ for each dimension |
| `NNodes` | Number of Chebyshev nodes per dimension |
| `MaxRank` | Maximum TT rank specified at construction |
| `TtRanks` | Actual TT ranks $[1, r_1, \ldots, r_{d-1}, 1]$ after build |
| `CompressionRatio` | Ratio of full tensor size to TT storage size |
| `TotalBuildEvals` | Number of function evaluations used during build. After `WithAutoOrder()`, those of all its builds |
| `Method` | Build method that produced the current cores: `"cross"` or `"svd"` |
| `BuildWarning` | Warning when the build misses tolerance or is wrong at one of its `checkPoints` |
| `DimOrder` | Which of your dimensions each stored core holds. It changes after `Reorder()` or `WithAutoOrder()` |

Points, dimension indices, `Domain` and `NNodes` use your dimension order, also after a reorder.
Only `DimOrder`, `TtRanks` and the positions in `OrthLeft` and `OrthRight` follow the stored order.

## Canonicalization — `OrthLeft` / `OrthRight`

Push R factors through the TT chain so cores up to `position` are
left-orthogonal (`Q^T Q = I` after the `(rL*n, rR)` unfolding) or so cores
beyond `position` are right-orthogonal. The represented tensor is unchanged.
Useful as a primitive for downstream algorithms.

```csharp
tt.OrthLeft(position: 2);   // cores 0 and 1 become left-orthogonal
tt.OrthRight(position: 0);  // cores 1, 2, ... become right-orthogonal
```

## Inner Product

Frobenius inner product of two TTs' Chebyshev coefficient tensors:

```csharp
double ip = ttA.InnerProduct(ttB);  // sum_i C_a[i] * C_b[i]
```

It is the sum of the products of matching Chebyshev coefficients. Use it to compare two models. It
is not the integral of $f \cdot g$: it ignores the size of the domain and the integral of each
polynomial. For $f = g = x - 1$ on $[0, 2] \times [0, 3]$ it returns 1, while the integral is 2.

Both TTs must share the same `NumDimensions`, `Domain`, `NNodes`, and `DimOrder`.

## Static Factories — `Nodes` / `FromValues`

```csharp
var (nodesPerDim, shape) = ChebyshevTT.Nodes(new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 8, 8 });

// Build a TT from values on the full grid, last dimension fastest (skip TT-Cross):
double[] dense = [.. nodesPerDim[0].SelectMany(x => nodesPerDim[1].Select(y => Math.Sin(x) * y))];
var tt = ChebyshevTT.FromValues(dense,
    new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 8, 8 },
    maxRank: 10, tolerance: 1e-6);
```

`FromValues` compresses an already materialized dense tensor with TT-SVD. It is
not a sparse sampling path and should be used only when the full value array is
deliberately feasible.

## Materialization — `ToDense`

```csharp
double[] flat = tt.ToDense();   // row-major Π nNodes
```

Throws `OverflowException` if the dense shape or byte count exceeds supported
array limits. Use for inspection and round-trip testing, not high-dimensional
production workflows.

## Slicing & Extrusion — `Slice` / `Extrude`

```csharp
var sliced = tt.Slice((0, 0.5));                           // dim 0 fixed at 0.5
var extruded = tt.Extrude((1, new[] { 0.0, 1.0 }, 5));     // add a constant dim at index 1
```

Both take one or more tuples, like the other classes. `Slice` uses barycentric interpolation
along the sliced dim's value-space core and absorbs the resulting matrix into a neighbor. A fast
path triggers when `value` exactly matches a stored Chebyshev node.

## Algebra

Rounding, addition and axis reordering scale temporary matrices before
factorization and restore the scale in the resulting cores. This keeps
relative truncation meaningful for very small and very large signals.

```csharp
var sum  = ttA + ttB;          // block-diagonal stacking, then TT-SVD round
var diff = ttA - ttB;
var neg  = -ttA;               // unary
var dbl  = 2.0 * ttA;          // scalar mul (commutative)
var half = ttA / 2.0;          // throws DivideByZeroException on zero

// In-place equivalents (mutate the receiver, return void):
ttA.AddInPlace(ttB);
ttA.SubInPlace(ttB);
ttA.ScalarMulInPlace(2.0);
ttA.ScalarDivInPlace(2.0);
ttA.NegateInPlace();
ttA.RoundInPlace(1e-10);       // explicit TT-SVD recompression
```

`+` and `-` round to the larger of the two operands' `MaxRank` with a default
TT-SVD tolerance of `1e-12`. Use `RoundInPlace(tolerance)` when you need
tighter or looser control. A term about 10<sup>12</sup> times smaller than the other can be
lost, along with its derivatives. Evaluate the two models separately when that matters.

## Choosing Parameters

### maxRank

The maximum TT rank controls the trade-off between accuracy and cost. Higher rank allows more complex cross-variable interactions to be captured.

- **Separable or nearly additive functions** often need low rank.
- **Moderate coupling** may need ranks around 10--15 in smooth option-pricing-style examples.
- **Strong or localized coupling** may need higher rank, more sweeps, more nodes, or a different approximation strategy.

TT-Cross adaptively selects the actual rank up to `maxRank` based on the SVD
singular value decay. Setting `maxRank` higher than needed can increase work
because it raises the allowed rank caps, but the adaptive truncation can still
keep the final ranks below that cap.

### nNodes

Node counts follow the same guidelines as `ChebyshevApproximation`: 7--15 nodes per dimension is often a useful starting range for smooth functions. For analytic functions, polynomial interpolation can converge rapidly as nodes increase, but TT accuracy also depends on rank truncation and TT-Cross sampling. If increasing `nNodes` does not improve held-out error, inspect `maxRank`, `tolerance`, and seed sensitivity.

### tolerance

The convergence tolerance for TT-Cross (default $10^{-6}$). A successful build meets this threshold on its fixed check set and any additional verification sample. Lower tolerance may require more sweeps and higher effective rank, and it does not replace held-out validation on physical points.

### Name the points that matter

A build checks itself at a few random nodes. These can miss a narrow peak, and the build then reports
success. If you know where something happens, name the point:

```csharp
double SmoothWithPeak(double[] x) =>
    Math.Exp(-0.3 * x.Sum()) + 5 * Math.Exp(-40 * x.Sum(v => (v - 0.3) * (v - 0.3)));

double[] peak = [0.3, 0.3, 0.3, 0.3, 0.3];
var model = new ChebyshevTT(
    SmoothWithPeak,
    domain: Enumerable.Repeat(new[] { -1.0, 1.0 }, 5).ToArray(),
    nNodes: [51, 51, 51, 51, 51],
    tolerance: 1e-5);

model.Build(seed: 1);
Console.WriteLine($"{Math.Abs(model.Eval(peak) - SmoothWithPeak(peak)):E0}");
model.Build(seed: 1, checkPoints: [peak]);
Console.WriteLine($"{Math.Abs(model.Eval(peak) - SmoothWithPeak(peak)):E0}");
```

It prints:

```text
5E+000
2E-007
```

The first build missed the peak, and `BuildWarning` stayed null. That happened with four of the six
seeds from 0 to 5. With `checkPoints`, TT-Cross must fit the grid node nearest to each point. The
finished model is then compared with your function at the points themselves. The error allowed at
each point is the tolerance times the root mean square of the model on its grid. If an error is
larger, `BuildWarning` names the worst point: use more nodes or a smaller tolerance. Peaks that you
did not name can still be missed.

`WithAutoOrder` takes `checkPoints` too, in your order of the dimensions.

### seed

The random seed for TT-Cross initialization. The default, 0, makes builds repeatable. Pass `null` for a random start. Different seeds may produce different ranks and held-out errors; retry seeds when ranks are near `maxRank` or validation error is unstable.

## Troubleshooting

| Symptom | Likely cause | First action |
|---------|--------------|--------------|
| Held-out error is high and ranks are near `maxRank` | Rank cap is active | Raise `maxRank`, then check whether error falls for the same seed |
| Held-out error is high but ranks are low | Node resolution or sampling path may be limiting | Increase `nNodes`; if error is seed-sensitive, retry seeds or increase `maxSweeps` |
| `ErrorEstimate()` is small but held-out error is not | Trailing coefficient-core diagnostic misses TT-Cross sampling or rank truncation error | Trust held-out validation over `ErrorEstimate()` |
| Different seeds give materially different errors | Adaptive cross pivots are unstable for this function/rank cap | Run a small seed sweep and choose parameters that are robust, not just the best seed |
| Dense methods throw overflow or allocation errors | `svd`, `FromValues`, or `ToDense()` need the full tensor | Use `Build(method: "cross")` or reduce the dense problem size |
| Greeks are inaccurate near boundaries | Differentiation amplifies fit error, most strongly near the domain edges | Add nodes, tighten the tolerance or raise `maxRank`, widen the domain, and compare against analytical checks |

## Theory

### TT decomposition

The Tensor Train format [2] represents a $d$-dimensional tensor $A[i_1, \ldots, i_d]$ as a chain of matrix products:

$$
A[i_1, \ldots, i_d] = G_1[i_1] \cdot G_2[i_2] \cdots G_d[i_d]
$$

where each $G_k[i_k]$ is an $r_{k-1} \times r_k$ matrix (a slice of the 3-index core along the node axis). The boundary conditions $r_0 = r_d = 1$ ensure the product yields a scalar.

The TT ranks $r_k$ measure the coupling between the first $k$ and the remaining $d - k$ dimensions in the sampled tensor. For a function that factors as $f = g(x_1, \ldots, x_k) \cdot h(x_{k+1}, \ldots, x_d)$, the rank across that split is 1. Additive or weakly coupled structure usually gives low rank; general functions can require higher rank.

### Maxvol algorithm

The maxvol algorithm [3] finds $r$ rows of an $m \times r$ tall matrix $A$ such that the $r \times r$ submatrix has approximately maximal determinant (the maximal-volume *concept* is from [4]). Finding the exact maximum-volume submatrix is NP-hard, so maxvol is a greedy iterative swap that converges to a quasi-maximal-volume submatrix. This is used within TT-Cross to select the most informative grid index combinations for function evaluation.

The implementation uses:
1. **Column-pivoted QR** on $A^T$ for initialization (selects the $r$ most linearly independent rows)
2. **Iterative row-swapping refinement** until the coefficient matrix $B = A \cdot A[\text{idx}]^{-1}$ satisfies $\|B\|_{\max} \leq 1.05$

### Value-to-coefficient conversion

After the TT decomposition produces value cores (containing function values at Chebyshev nodes), each core is converted to a coefficient core via the DCT-II along the node axis. This reuses the same `ChebyshevCoefficients1D` routine used by `ChebyshevApproximation`, applying it fiber-by-fiber: for each fixed $(i, k)$ pair in the left and right rank indices, the 1D fiber along the node axis is transformed from values to Chebyshev coefficients.

Evaluation then contracts the Chebyshev polynomial vectors $[T_0(x), T_1(x), \ldots, T_{n-1}(x)]$ against the coefficient cores, which is a standard TT inner product.

## References

1. Oseledets, I. V. & Tyrtyshnikov, E. E. (2010). "TT-cross approximation for multidimensional arrays." *Linear Algebra and its Applications* 432(1):70--88.
2. Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on Scientific Computing* 33(5):2295--2317.
3. Goreinov, S. A., Oseledets, I. V., Savostyanov, D. V., Tyrtyshnikov, E. E. & Zamarashkin, N. L. (2010). "How to Find a Good Submatrix." In *Matrix Methods: Theory, Algorithms and Applications*, World Scientific, pp. 247--256. (the maxvol algorithm)
4. Goreinov, S. A., Tyrtyshnikov, E. E. & Zamarashkin, N. L. (1997). "A theory of pseudoskeleton approximations." *Linear Algebra and its Applications* 261:1--21. (maximal-volume concept)

[Citations](citations.md#tensor-train-algorithms) lists further reading.

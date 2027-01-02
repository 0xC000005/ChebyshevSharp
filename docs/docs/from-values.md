---
title: Pre-computed Values
---

# Pre-computed Values

## Motivation -- Nodes First, Values Later

In production environments -- HPC clusters, distributed pricing engines, cloud
compute -- the function to be interpolated often cannot be called from within
C#. The evaluation may run on a separate process, a remote node, or inside
a proprietary pricing library.

ChebyshevSharp's standard workflow (constructor + `Build()`) requires a C#
delegate. The **pre-computed values** workflow decouples node generation from
function evaluation:

1. **Generate nodes** -- call `Nodes()` to get the Chebyshev grid points.
2. **Evaluate externally** -- feed the points to your own pricing engine.
3. **Load values** -- call `FromValues()` to construct the interpolant.

The resulting object is usable for stored-tensor operations: evaluation,
derivatives, integration, rootfinding, optimization, algebra,
extrusion/slicing, serialization, and error estimation. It cannot call
`Build()` again because it does not retain a callable function.

## Workflow

### ChebyshevApproximation

```csharp
using ChebyshevSharp;

// Step 1: Get nodes (no function needed)
NodeInfo info = ChebyshevApproximation.Nodes(
    domain: new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 2.0 } },
    nNodes: new[] { 15, 11 }
);
// info.NodesPerDim  -> double[2][] (15 nodes, 11 nodes)
// info.FullGrid     -> double[165][] (each row is one [x0, x1] point)
// info.Shape        -> int[] { 15, 11 }

// Step 2: Evaluate externally
// Each row of FullGrid is one (x0, x1) point.
// Feed these to your pricing engine, collect results.
double[] values = new double[info.FullGrid.Length];
for (int i = 0; i < info.FullGrid.Length; i++)
    values[i] = MyPricingEngine(info.FullGrid[i]);

// Step 3: Build from values
var cheb = ChebyshevApproximation.FromValues(
    values,
    domain: new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 2.0 } },
    nNodes: new[] { 15, 11 }
);

// Now use it like any other interpolant
double price    = cheb.Eval(new[] { 0.5, 1.0 });
double delta    = cheb.Eval(new[] { 0.5, 1.0 }, new[] { 1, 0 });
double integral = cheb.Integrate();
```

### ChebyshevSpline

For piecewise interpolation with knots, the same pattern applies per piece:

```csharp
using ChebyshevSharp;

// Step 1: Get per-piece nodes
SplineNodeInfo info = ChebyshevSpline.Nodes(
    domain: new[] { new[] { -1.0, 1.0 } },
    nNodes: new[] { 15 },
    knots: new[] { new[] { 0.0 } }
);
// info.Pieces      -> SplinePieceNodeInfo[] (2 pieces)
// info.NumPieces   -> 2
// info.PieceShape  -> int[] { 2 }

// Step 2: Evaluate each piece externally
double[][] pieceValues = new double[info.NumPieces][];
for (int p = 0; p < info.NumPieces; p++)
{
    SplinePieceNodeInfo piece = info.Pieces[p];
    pieceValues[p] = new double[piece.FullGrid.Length];
    for (int i = 0; i < piece.FullGrid.Length; i++)
        pieceValues[p][i] = MyPricingEngine(piece.FullGrid[i]);
}

// Step 3: Build
var spline = ChebyshevSpline.FromValues(
    pieceValues,
    domain: new[] { new[] { -1.0, 1.0 } },
    nNodes: new[] { 15 },
    knots: new[] { new[] { 0.0 } }
);
```

### ChebyshevTT

`ChebyshevTT.FromValues()` compresses a dense value tensor with TT-SVD. It is
useful when another system has already produced a full Chebyshev grid and you
want TT storage afterward. It is not a sparse alternative to TT-Cross; the input
array must still contain every row-major grid value.

```csharp
using ChebyshevSharp;

var (nodes, shape) = ChebyshevTT.Nodes(new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    new[] { 8, 8 });

double[] values = new double[shape[0] * shape[1]];
for (int i = 0; i < shape[0]; i++)
    for (int j = 0; j < shape[1]; j++)
        values[i * shape[1] + j] = Math.Sin(nodes[0][i]) * Math.Cos(nodes[1][j]);

var tt = ChebyshevTT.FromValues(
    values,
    domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    nNodes: shape,
    maxRank: 6,
    tolerance: 1e-10);
```

For high-dimensional models, prefer `new ChebyshevTT(...).Build(method: "cross")`
unless the dense tensor is intentionally small enough to materialize.

## Fit Existing Results at Scattered Points

If you already have a file of results and cannot choose the points, use
`FromSamples()`. It fits a polynomial by least squares and returns an ordinary
`ChebyshevApproximation`. The file here stands for 500 stored option prices,
rounded to the cent:

```csharp
using System.Globalization;
using ChebyshevSharp;
using MathNet.Numerics.Distributions;

// Write a file of option prices. Yours already exists.
static double Price(double spot, double vol)
{
    double d1 = (Math.Log(spot / 100) + 0.03 + vol * vol / 2) / vol;
    return spot * Normal.CDF(0, 1, d1) - 100 * Math.Exp(-0.03) * Normal.CDF(0, 1, d1 - vol);
}
var random = new Random(0);
File.WriteAllLines("results.csv", Enumerable.Range(0, 500).Select(_ =>
{
    double spot = 80 + 40 * random.NextDouble(), vol = 0.1 + 0.3 * random.NextDouble();
    return FormattableString.Invariant($"{spot:F4},{vol:F4},{Price(spot, vol):F2}");
}));

double[][] rows = File.ReadLines("results.csv")
    .Select(line => line.Split(',').Select(x => double.Parse(x, CultureInfo.InvariantCulture)).ToArray())
    .ToArray();
double[][] points = rows.Select(r => r[..2]).ToArray();
double[] values = rows.Select(r => r[2]).ToArray();
double[][] domain = [[80, 120], [0.1, 0.4]];

// Keep the last 100 rows to measure the error.
var model = ChebyshevApproximation.FromSamples(points[..400], values[..400], domain, degree: 6);
if (model.BuildWarning != null) Console.WriteLine(model.BuildWarning);

double[] fitted = model.EvalBatch(points[400..]);
double rms = Math.Sqrt(fitted.Zip(values[400..], (a, b) => (a - b) * (a - b)).Average());
Console.WriteLine($"{rms:F4}");                             // 0.0140
Console.WriteLine($"{model.Eval([100, 0.2], [1, 0]):F4}");  // 0.5994, the exact delta is 0.5987
```

The error figures below are RMS errors for `exp((x + y - z) / 2)` with each input
between -3 and 3. Each case was run with five sets of random samples.

- **Number of samples.** In `d` dimensions, degree `p` has `(p + d)! / (p! d!)`
  terms: 28 in the option example. Use at least three times as many samples. With fewer samples
  than terms you get an error. A fit with about 1,000 terms takes several seconds.
- **Check with rows you left out.** The error on the rows used for the fit is
  too low. With 88 uniform samples and the 84 terms of degree 6 it was about 0.002
  or less, while the true error was 0.18 to 0.35.
- **Correlated inputs.** The model is only good near the samples. We drew 400
  samples from normal inputs with correlation 0.99, cut off at -3 and 3. At degree 4
  the error was 0.002 near the samples and 10 to 16 over the whole domain. Rows you
  leave out do not show this, because they lie near the other samples. `Integrate()`,
  `SobolIndices()`, `Minimize()` and `Maximize()` use the whole domain, so do not
  trust them in this case.
- **Read `BuildWarning`.** It is set when the condition number of the fit is
  above 500. No warning does not mean the whole domain is fine. With correlation 0.5
  and degree 3 there was no warning, and the error was up to 0.07 near the samples
  and about 2 over the domain. Normal inputs without any correlation gather in the
  middle too: up to 0.17 and about 2, also without a warning.
  A `.json` file keeps the warning, a `.pcb` file does not.
- **If you can choose the points, use `Nodes()` and `FromValues()`.** In the
  option example a grid of 25 points is about as accurate as the 400 samples.

## Indexing Convention

The last index varies fastest. With two inputs and `n1` nodes in the second,
`values[i * n1 + j]` is the function value at `(NodesPerDim[0][i], NodesPerDim[1][j])`.

For `ChebyshevApproximation.Nodes()`, the rows of `FullGrid` follow row-major
(C-order) enumeration, so iterating over `FullGrid` in order and storing the
results in a flat `double[]` produces the correct tensor layout automatically.
For `ChebyshevTT.Nodes()`, construct the same row-major order explicitly by
making the last index vary fastest, as shown in the TT example above.

On a 2 × 3 grid the order is (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2).

<figure>

![A grid of two rows and three columns. The numbers 0, 1, 2 run along the first row and 3, 4, 5 along the second.](../images/grid-order-light.svg)
![A grid of two rows and three columns. The numbers 0, 1, 2 run along the first row and 3, 4, 5 along the second.](../images/grid-order-dark.svg)

<figcaption>Figure 1. The order of the values for two nodes in x and three in y. Go along y first, then move to the next x.</figcaption>
</figure>

Nodes run from low to high. On $[a, b]$ with $n$ nodes they are

$$
\begin{aligned}
x_i &= \frac{a+b}{2} - \frac{b-a}{2}\cos\frac{(2i+1)\pi}{2n},\\
i &= 0, \ldots, n-1
\end{aligned}
$$

These are Type I nodes, which leave out both endpoints. If your values are on a
Chebyshev--Lobatto grid, which includes them, resample onto the Type I nodes first.

> **Warning: Use row-major (C-order) layout.**
> The flat `double[]` passed to `FromValues()` must be in row-major order
> (last index varies fastest). Do **not** use column-major (Fortran-order)
> layout, which would silently produce incorrect tensor entries and lead to
> wrong interpolation results.

For **spline pieces**, the list order follows row-major multi-index enumeration
over `PieceShape`. In 2D with `knots = { { 0.0 }, { 1.0 } }` on domain
`[[-1,1], [0,2]]`, the four pieces are:

| Index | PieceIndex | SubDomain |
|-------|------------|-----------|
| 0 | (0, 0) | [(-1, 0), (0, 1)] |
| 1 | (0, 1) | [(-1, 0), (1, 2)] |
| 2 | (1, 0) | [(0, 1), (0, 1)] |
| 3 | (1, 1) | [(0, 1), (1, 2)] |

## Mathematical Justification

Everything the interpolant needs -- *except* the function values themselves --
depends only on the node positions:

| Pre-computed data | Depends on |
|-------------------|------------|
| Chebyshev nodes | domain, nNodes |
| Barycentric weights | nodes |
| Differentiation matrices | nodes, weights |
| Fejer quadrature weights | nodes |

The function values appear only in `TensorValues`. The Chebyshev nodes are
the zeros of $T_n(x)$, mapped to each dimension's domain [1, Ch. 3]. Since `FromValues()` computes all numerical pre-computation from the
same node formula as `Build()`, evaluation and derivative results match a
`Build()`-based interpolant from the same values. Runtime metadata differs:
`Function` is `null`, and build timing or evaluation-count metadata may differ.

## Examples

### 1-D: sin(x) on [0, pi]

```csharp
using ChebyshevSharp;

NodeInfo info = ChebyshevApproximation.Nodes(new[] { new[] { 0.0, Math.PI } }, new[] { 20 });

double[] values = new double[info.FullGrid.Length];
for (int i = 0; i < info.FullGrid.Length; i++)
    values[i] = Math.Sin(info.FullGrid[i][0]);

var cheb = ChebyshevApproximation.FromValues(values,
    new[] { new[] { 0.0, Math.PI } }, new[] { 20 });

// Integral of sin(x) on [0, pi] ~ 2.0
double integral = cheb.Integrate();
Console.WriteLine(integral);  // 1.9999999999999998
```

### Combine with Algebra

```csharp
// Two proxies built externally
var chebA = ChebyshevApproximation.FromValues(
    valsA, domain, nNodes);
var chebB = ChebyshevApproximation.FromValues(
    valsB, domain, nNodes);

// Portfolio-level proxy
var portfolio = 0.6 * chebA + 0.4 * chebB;
```

### Save and Load

```csharp
cheb.Save("my_proxy.json");
var loaded = ChebyshevApproximation.Load("my_proxy.json");
```

## Error Handling

| Error | Raised when |
|-------|-------------|
| `ArgumentException` (shape) | `tensorValues.Length` does not equal the product of `nNodes` |
| `ArgumentException` (NaN/Inf) | `tensorValues` contains non-finite values |
| `ArgumentException` (dimensions) | `nNodes.Length != domain.Length` |
| `ArgumentException` (domain) | `lo >= hi` for any dimension |
| `InvalidOperationException` (build) | Calling `Build()` on a `FromValues` object (`Function` is null) |

> **Calling `Build()` on a `FromValues` result:**
> Objects created via `FromValues()` have `Function = null`. To re-build
> with a different set of values, create a new object via `FromValues()`.
> To re-build from a callable, create a new `ChebyshevApproximation` or
> `ChebyshevSpline`, or `ChebyshevTT` with that function and call `Build()` on
> the new object.

## Combining with Other Features

Objects created via `FromValues()` support the stored-interpolant operations for
their class:

- **Evaluation & derivatives** -- `Eval()`, `EvalBatch()`, `EvalMulti()`
- **Calculus** -- `Integrate()`, `IntegrateOut()`, `Roots()`, `Minimize()`, `Maximize()`
- **Algebra** -- `+`, `-`, `*`, `/` (including with `Build()`-based objects)
- **Extrusion & slicing** -- `Extrude()`, `Slice()`
- **Serialization** -- `Save()`, `Load()`
- **Error estimation** -- `ErrorEstimate()`

Methods that require the original callable function, such as `Build()`, are
not available on `FromValues()` results.

> **Note:** `ChebyshevSlider` does **not** support `Nodes()` or `FromValues()`.
> The sliding technique builds a separate low-dimensional interpolant for each
> partition group, each requiring a different subset of dimensions evaluated at
> pivot values for the remaining dimensions. There is no single "nodes first,
> values later" grid that covers this decomposition. To use pre-computed values
> with a slider-like workflow, build a `ChebyshevApproximation` from values for
> each group independently.

## API Reference

### `ChebyshevApproximation.Nodes()`

| Parameter | Type | Description |
|-----------|------|-------------|
| `domain` | `double[][]` | Bounds per dimension (`new[] { lo, hi }` each) |
| `nNodes` | `int[]` | Nodes per dimension |

**Returns** `NodeInfo` with properties:

| Property | Type | Description |
|----------|------|-------------|
| `NodesPerDim` | `double[][]` | Chebyshev nodes for each dimension, sorted ascending |
| `FullGrid` | `double[][]` | Full Cartesian product grid, shape (totalPoints, numDimensions) |
| `Shape` | `int[]` | Expected tensor shape (equal to `nNodes`) |

### `ChebyshevApproximation.FromValues()`

| Parameter | Type | Description |
|-----------|------|-------------|
| `tensorValues` | `double[]` | Function values, flat array of length `Product(nNodes)` |
| `domain` | `double[][]` | Bounds per dimension |
| `nNodes` | `int[]` | Nodes per dimension |
| `maxDerivativeOrder` | `int` (default 2) | Maximum derivative order |

**Returns** `ChebyshevApproximation` with `Function = null`.

### `ChebyshevApproximation.FromSamples()`

| Parameter | Type | Description |
|-----------|------|-------------|
| `points` | `double[][]` | One row per sample, one coordinate per dimension |
| `values` | `double[]` | One result per row |
| `domain` | `double[][]` | Bounds per dimension. All samples must be inside |
| `degree` | `int` | Highest total degree |
| `maxDerivativeOrder` | `int` (default 2) | Maximum derivative order |

**Returns** `ChebyshevApproximation` with `Function = null` and `degree + 1` nodes per dimension.
Throws `ArgumentException` when the samples do not determine every term.

### `ChebyshevSpline.Nodes()`

| Parameter | Type | Description |
|-----------|------|-------------|
| `domain` | `double[][]` | Bounds per dimension |
| `nNodes` | `int[]` | Nodes per dimension per piece |
| `knots` | `double[][]` | Knot positions per dimension |

**Returns** `SplineNodeInfo` with properties:

| Property | Type | Description |
|----------|------|-------------|
| `Pieces` | `SplinePieceNodeInfo[]` | Per-piece node info |
| `NumPieces` | `int` | Total number of pieces |
| `PieceShape` | `int[]` | Per-dimension piece counts |

Each `SplinePieceNodeInfo` contains:

| Property | Type | Description |
|----------|------|-------------|
| `PieceIndex` | `int[]` | Multi-index of this piece |
| `SubDomain` | `double[][]` | Sub-domain bounds for this piece |
| `NodesPerDim` | `double[][]` | Per-dimension node arrays |
| `FullGrid` | `double[][]` | Full Cartesian product grid |
| `Shape` | `int[]` | Tensor shape |

### `ChebyshevSpline.FromValues()`

| Parameter | Type | Description |
|-----------|------|-------------|
| `pieceValues` | `double[][]` | Per-piece values in row-major order |
| `domain` | `double[][]` | Bounds per dimension |
| `nNodes` | `int[]` | Nodes per dimension per piece |
| `knots` | `double[][]` | Knot positions per dimension |
| `maxDerivativeOrder` | `int` (default 2) | Maximum derivative order |

**Returns** `ChebyshevSpline` with `Function = null`.

### `ChebyshevTT.Nodes()`

| Parameter | Type | Description |
|-----------|------|-------------|
| `domain` | `double[][]` | Bounds per dimension |
| `nNodes` | `int[]` | Nodes per dimension |

**Returns** `(double[][] nodesPerDim, int[] shape)`.

### `ChebyshevTT.FromValues()`

| Parameter | Type | Description |
|-----------|------|-------------|
| `tensorValues` | `double[]` | Dense row-major values, length `Product(nNodes)` |
| `domain` | `double[][]` | Bounds per dimension |
| `nNodes` | `int[]` | Nodes per dimension |
| `maxRank` | `int?` (default: the largest node count, but at least 10) | Maximum TT rank |
| `tolerance` | `double` (default `1e-6`) | Non-negative TT-SVD truncation tolerance |

**Returns** `ChebyshevTT` with no callable function and `Method = "svd"`.
`BuildWarning` is set when `maxRank` is too small for `tolerance`.

## See Also

- [Chebyshev Algebra](algebra.md) -- arithmetic operators
- [Calculus](calculus.md) -- integrate, find roots, optimize
- [Extrusion & Slicing](extrude-slice.md) -- add/fix dimensions
- [Serialization & Construction](serialization.md) -- persist FromValues objects

## References

1. Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.* SIAM.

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

## Indexing Convention

The tensor entries must satisfy:

$$
\texttt{values}[i_0 \cdot n_1 \cdots n_{d-1} + i_1 \cdot n_2 \cdots n_{d-1} + \cdots + i_{d-1}]
= f\!\bigl(\texttt{NodesPerDim}[0][i_0],\; \texttt{NodesPerDim}[1][i_1],\; \ldots\bigr)
$$

For `ChebyshevApproximation.Nodes()`, the rows of `FullGrid` follow row-major
(C-order) enumeration, so iterating over `FullGrid` in order and storing the
results in a flat `double[]` produces the correct tensor layout automatically.
For `ChebyshevTT.Nodes()`, construct the same row-major order explicitly by
making the last index vary fastest, as shown in the TT example above.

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
the zeros of $T_n(x)$, mapped to each dimension's domain (Trefethen 2013,
Ch. 3). Since `FromValues()` computes all numerical pre-computation from the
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
Console.WriteLine(integral);  // 1.9999999...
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

## Solve for a Function You Do Not Have

Sometimes the function is the answer: a value function, a policy, or a price that
depends on its own future price.

The value of a model at any point is a weighted sum of its values on the grid.
`Basis(points)` returns those weights, one row per point. Multiply it by the grid
values to get the values at the points. `Basis(points, new[] { 1, 0 })` does the same
for the derivative with respect to the first input.

You do not need the grid values to get the matrix, so an equation for a function
becomes a linear system for a few numbers:

1. Make a model with `null` as the function and `deferBuild: true`. It has a grid and no values.
2. Get the grid with `GetEvaluationPoints()`. With two inputs, `.Chunk(2).ToArray()`
   turns the flat array into one row per point.
3. Write the equation at the grid points, with `Basis()` wherever the unknown function appears.
4. Solve, and give the result to `SetOriginalFunctionValues()`. You now have an ordinary model.

### A price from one linear solve

A stock pays a dividend that grows at a random rate x. The next rate is
x' = mean + rho (x - mean) + noise. The ratio of price to dividend, v, solves

v(x) = E[ beta exp(theta x') (1 + v(x')) ].

The unknown v is on both sides. On the grid the equation reads v = P (1 + v), so one
solve gives the answer. The solver comes from MathNet.Numerics, which is installed with
ChebyshevSharp:

```csharp
using ChebyshevSharp;
using MathNet.Numerics.LinearAlgebra;

double beta = 0.95, theta = -1.5, mean = 0.0179, rho = -0.139, sigma = 0.0348;
int n = 12;
var model = new ChebyshevApproximation(
    null, new[] { new[] { mean - 0.3, mean + 0.3 } }, new[] { n }, deferBuild: true);
double[] x = model.GetEvaluationPoints();

// The noise is normal. Average over 29 equally spaced shocks, from -7 to 7 standard deviations.
double[] shocks = Enumerable.Range(-14, 29).Select(k => k / 2.0).ToArray();
double total = shocks.Sum(z => Math.Exp(-z * z / 2));

var P = Matrix<double>.Build.Dense(n, n);
foreach (double z in shocks)
{
    double[][] next = x.Select(g => new[] { mean + rho * (g - mean) + sigma * z }).ToArray();
    var basis = Matrix<double>.Build.DenseOfArray(model.Basis(next));
    double weight = Math.Exp(-z * z / 2) / total;
    P += Matrix<double>.Build.Dense(n, n,
        (i, j) => weight * beta * Math.Exp(theta * next[i][0]) * basis[i, j]);
}

// v = P (1 + v), so (I - P) v = P 1. The row sums of P are P 1.
var v = (Matrix<double>.Build.DenseIdentity(n) - P).Solve(P.RowSums());
model.SetOriginalFunctionValues(v.ToArray());
Console.WriteLine($"{model.Eval(new[] { mean }):F10}");  // 12.4812365818
```

Burnside (1998) gives the exact answer as a series. At 101 points across the domain, the
largest relative error of this model is 2e-13.

### Good to know

- All points must be inside the domain. Choose it so that next period's state stays
  inside, or clip the state and accept an error near the edge.
- The matrix stores one number per point and grid node. 10,000 points on a 30 x 30 grid
  take 72 MB. To evaluate a model you already have, use `EvalBatch()`.
- If the points do not change between passes of a loop, compute the matrix once, before the loop.
- `Basis()` is only on `ChebyshevApproximation`, so you cannot use knots. A kink in the unknown
  function, such as a borrowing limit, makes the fit converge slowly.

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

- **Evaluation & derivatives** -- `Eval()`, `EvalBatch()`, `EvalGrid()`, `EvalMulti()`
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

- Burnside, C. (1998). "Solving asset pricing models with Gaussian shocks."
  *Journal of Economic Dynamics and Control*, 22(3), 329-340.
- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.*
  SIAM. Chapter 3.

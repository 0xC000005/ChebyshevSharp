---
title: Error-Driven Construction
---

# Error-Driven Construction

`ChebyshevApproximation` and `ChebyshevSpline` can choose node counts from an
`errorThreshold`. Pass `null` for each dimension you want auto-sized. The build
starts auto-sized dimensions at 3 nodes, evaluates the dense grid, and doubles
the worst-contributing growable dimension until both the coefficient-tail
estimate and an off-grid validation pass are at or below `errorThreshold`.

If every auto-sized dimension reaches `maxN` first, the build returns the
interpolant on the last grid and sets `BuildWarning`. An earlier, smaller grid
can have had a smaller error.

`errorThreshold` must be finite and greater than zero. Use `maxN` to cap
runtime, not `NaN`, infinity, zero, or a negative threshold.

## Quick Start

```csharp
using ChebyshevSharp;

// Auto-N: every dim resolves automatically.
var cheb = new ChebyshevApproximation(
    function: x => Math.Sin(x[0]) + Math.Cos(x[1]),
    domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    nNodes: null,
    errorThreshold: 1e-8);
cheb.Build();  // starts at [3, 3] and stops at [12, 12]
Console.WriteLine(string.Join(", ", cheb.NNodes));  // 12, 12
Console.WriteLine(cheb.BuildWarning ?? "target met");  // target met

// Mixed: fix dim 1 at 15, auto-size dim 0 against the threshold.
var mixed = new ChebyshevApproximation(
    function: x => Math.Sin(8 * x[0]) + Math.Cos(x[1]),
    domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    nNodes: new int?[] { null, 15 },
    errorThreshold: 1e-6);
```

## Capacity Pre-Check (`GetOptimalN1`)

Before committing to a multi-dimensional build, you can size a single
dimension:

```csharp
int n = ChebyshevApproximation.GetOptimalN1(
    function: x => Math.Sin(x[0]),
    domain: (-1.0, 1.0),
    errorThreshold: 1e-8);
// n is the first doubling-loop candidate that satisfies the threshold,
// or maxN if the threshold is not met before the cap.
```

## Acceptance Check

A small coefficient tail can hide a mode such as T₃(x) = 4x³ − 3x,
which vanishes at all three initial roots. Before accepting a grid, the
builder varies one automatic axis at a time over its next set of roots.
At the cap it checks the interior extrema and the midpoints between each
outermost root and its boundary. It skips probes that round to a boundary
or a grid node. If double precision cannot represent the required interior
roots or any distinct interior probe on a capped axis, construction raises
an error before calling the function at an endpoint.

Some modes look constant on both the current and the next roots. T₂₄ equals 1
at every root of T₃ and T₆. Products such as T₃(x)T₃(y) vanish whenever only one
axis moves. If every axis passes, the builder therefore checks two more points
inside the domain. Each coordinate is the fractional part of the square root of
a different prime (√2, √3, √5, ...), scaled to its axis, so that the
coordinates do not depend on each other. The function must be finite at all of
these points.

The coefficient check uses the sum of the per-axis tails. The validation
check uses the largest observed residual. A value equal to the threshold
passes. The largest failing contribution among axes that can still grow
determines the next grid, with ties going to the lowest index. If only an
irregular probe fails, grow the automatic axis with the fewest nodes first.

The cached estimate after construction includes the larger of the tail sum
and the maximum observed validation residual. Probes count toward total
function calls. When a failed axis probe selects the next grid, its samples
are reused. Finite checks can still miss features between probes. Validate
important results at independent points.

If you know where a narrow feature is, pass it to the build, one array per point:

```csharp
var bump = new ChebyshevApproximation(
    function: x => Math.Exp(-0.3 * x[0]) + 5 * Math.Exp(-5000 * Math.Pow(x[0] - 0.2, 2)),
    domain: new[] { new[] { -1.0, 1.0 } },
    nNodes: null,
    errorThreshold: 1e-5,
    maxN: 1024);
bump.Build();
Console.WriteLine($"{bump.NNodes[0]} nodes, {bump.Eval([0.2]):F4}");
bump.Build(checkPoints: [[0.2]]);
Console.WriteLine($"{bump.NNodes[0]} nodes, {bump.Eval([0.2]):F4}");  // exact: 5.9418
```

It prints:

```text
6 nodes, 0.9418
768 nodes, 5.9418
```

The first build missed the bump. With `checkPoints`, the grid grows until the error at each point is
at most `errorThreshold` too. If `maxN` nodes are not enough, `BuildWarning` is set. This needs at
least one automatic node count. `ChebyshevSpline` and `ChebyshevSlider` do not take `checkPoints`.

The validation pass adds function evaluations to `NEvaluations`, so an auto-N
build can report more evaluations than the final dense grid size alone.

## Spline Per-Piece Threshold

`ChebyshevSpline` applies the threshold per piece — kink-adjacent pieces
refine more than smooth ones automatically:

```csharp
var spl = new ChebyshevSpline(
    function: x => Math.Abs(x[0]),
    domain: new[] { new[] { -1.0, 1.0 } },
    nNodes: null,
    knots: new[] { new[] { 0.0 } },
    errorThreshold: 1e-6);
spl.Build();
// Each piece in spl.Pieces hits the threshold.
```

## When the Cap Bites

If `maxN` is reached before the threshold is satisfied on any auto dim,
`BuildWarning` is set and the build returns the interpolant on the last grid.
Check its error before you use it, raise `maxN`, or relax the threshold.

```csharp
var cheb = new ChebyshevApproximation(
    function: x => Math.Sin(50 * x[0]),
    domain: new[] { new[] { -1.0, 1.0 } },
    nNodes: null,
    errorThreshold: 1e-12,
    maxN: 16);
cheb.Build();
if (cheb.BuildWarning != null) Console.Error.WriteLine(cheb.BuildWarning);
```

---
uid: ergonomics
title: Accessors and Metadata
---

# Accessors and Metadata

This page lists the properties, labels and constructor shortcuts that the four model
classes share.

## Descriptors

A free-form text label you can attach to any interpolant. JSON files keep it, and `ToString()` shows it.

```csharp
var approx = new ChebyshevApproximation(
    p => p[0] + p[1],
    domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    nNodes: new[] { 5, 5 });
approx.Build();
approx.Descriptor = "Black-Scholes 2D, vol=20%";
```

A clone keeps the descriptor. Slices, extrusions, integrals, sums and multiples of a dense model,
spline or slider start without one. Those of a tensor train keep it, and so does `ChebyshevSlider.IntegrateOut`. Give such a
model its own descriptor if the old one no longer fits.

## Derivative ID Registry

Stable session-local int per derivative-orders tuple:

```csharp
int delta = approx.GetDerivativeId(new[] { 1, 0 });
int gamma = approx.GetDerivativeId(new[] { 2, 0 });

double d = approx.Eval(point, delta);
double g = approx.Eval(point, gamma);
```

An id is a position in the registry, not a derivative order: `approx.Eval(point, 1)` is the
second derivative you registered.

The registry is per-instance and **does** persist across Save/Load on all
supported interpolant classes.

## Introspection

```csharp
bool ready = approx.Built;
string how = approx.GetConstructorType();
int[] ns = approx.NNodes;
int maxOrder = approx.MaxDerivativeOrder;
double? thr = approx.ErrorThreshold;          // Approx/Spline only
double[][]? sp = approx.GetSpecialPoints();   // Spline: its knots. Dense: normally null
int n = approx.GetNumEvaluationPoints();
double[] pts = approx.GetEvaluationPoints();  // length = n × ndim, row-major
```

Pieces of a spline can have different node counts. `GetUsedNs()` on a spline returns one array per piece.

## Cloning

```csharp
ChebyshevApproximation clone = approx.Clone();
// clone.Function == null; clone is independent of source
```

## Supplying Values Yourself (Approximation + Spline)

Instead of calling `Build()`, you can compute the values elsewhere and hand them over.
`GetEvaluationPoints()` lists the points, and `SetOriginalFunctionValues()` takes one value
per point in the same order.

```csharp
var deferred = new ChebyshevApproximation(
    _ => throw new InvalidOperationException("not used"),
    domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    nNodes: new[] { 5, 5 },
    deferBuild: true);
// deferred.Built == false; Eval/Save throw.

double[] precomputed = new double[25];
deferred.SetOriginalFunctionValues(precomputed);
// deferred.Built == true; constructor type is "from_values".
```

`ChebyshevSpline` works the same way and needs no `deferBuild`. Its node counts must be fixed.
`Build()` throws once you have supplied values, so it cannot replace them.

## Typed Domain/Ns/SpecialPoints Records

```csharp
var d = new Domain(new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } });
double[][] back = d;          // implicit Domain -> double[][]
Domain again = back;          // implicit double[][] -> Domain
```

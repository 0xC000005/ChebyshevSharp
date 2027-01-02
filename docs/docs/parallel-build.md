---
title: Parallel Build & Progress Reporting
---

# Parallel Build & Progress Reporting

ChebyshevSharp has two constructor options for builds:

- `nWorkers` (`int?`), on every class except `ChebyshevTT`: null (sequential, default), `-1` (`Environment.ProcessorCount`), or positive int (`Parallel.For` pool size). Your function must then be safe to call from several threads at once.
- `progress` (`IProgress<int>?`): the number of evaluations so far for Approx/Spline/Slider, or of sweeps for TT-Cross.

## Thread-safety contract

When `nWorkers` is non-null, the user-supplied function may be invoked concurrently from multiple threads via `Parallel.For`. Functions that capture mutable state must use locks or external synchronization. Functions that are pure (no captured mutable state) need no special handling.

```csharp
// Pure function: thread-safe by construction.
double F(double[] p) => Math.Sin(p[0]) + Math.Cos(p[1]);
var ap = new ChebyshevApproximation(F,
    new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    new[] { 32, 32 },
    nWorkers: -1);  // use all cores
ap.Build();
```

```csharp
// Captures shared state — wrap in lock if used with nWorkers != null.
int callCount = 0;
object lockObj = new();
double F2(double[] p)
{
    lock (lockObj) callCount++;
    return p[0] * p[0];
}
```

An exception from your function or progress callback stops the build and reaches you unchanged,
with or without `nWorkers`. If several workers fail, you get one of their exceptions.

## Progress reporting

Each report is the number of function evaluations made so far in the build. It goes up by one each time, also with `nWorkers`.

With fixed node counts you know the total in advance:

- `GetNumEvaluationPoints()` on `ChebyshevApproximation` and `ChebyshevSpline`
- `TotalBuildEvals` on `ChebyshevSlider`, which like the reports leaves out the one evaluation at the pivot

Automatic node counts and `AutoKnots` decide as they go how many evaluations they need, so there is no total to show. Every evaluation is still reported, including accuracy checks and the search for kinks.

For `ChebyshevTT`, progress is only reported by the TT-Cross path and counts completed sweeps up to `maxSweeps`. `WithAutoOrder` counts the sweeps of all its builds together. TT-SVD does not report progress.

```csharp
class Counter : IProgress<int>
{
    public void Report(int n) => Console.Write($"\r{n} evaluations done");
}

var ap = new ChebyshevApproximation(
    function: F,
    domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    nNodes: new[] { 32, 32 },
    progress: new Counter());
ap.Build();
```

In a console program, .NET's own `Progress<int>` runs your callback on thread-pool threads. Calls can then arrive out of order, and the last one may not show the total. In a desktop app it runs them in order on the UI thread.

With `nWorkers`, reports are made one at a time, so a slow callback slows the build.

## Tensor trains

`ChebyshevTT` has no `nWorkers`. TT-Cross chooses each batch of points from the previous one, so it does not evaluate a whole grid at once. It reports progress after each sweep and may stop before `maxSweeps`.

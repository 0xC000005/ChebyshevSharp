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

## Take many points per call

Your function can also take all the points the build needs at that moment. It gets a `double[,]`
with one point per row, and returns a `double[]` with one value per row. Use this when your pricer
works on batches, runs on a GPU or sits behind a network call, or to choose yourself how the work is
spread over threads:

```csharp
// SlowPrice takes one point: spot, strike, time, volatility, rate.
double[] PriceAll(double[,] x)
{
    var values = new double[x.GetLength(0)];
    Parallel.For(0, values.Length, i =>
        values[i] = SlowPrice(x[i, 0], x[i, 1], x[i, 2], x[i, 3], x[i, 4]));
    return values;
}

double[][] domain = [[80, 120], [90, 110], [0.25, 1], [0.15, 0.35], [0.01, 0.08]];
var tt = new ChebyshevTT(PriceAll, domain, [9, 9, 9, 9, 9], maxRank: 20, tolerance: 1e-3);
tt.Build();
```

With a 200-step binomial tree for an American put as `SlowPrice`, this build took 38 ms on six cores.
One point per call took 195 ms. Both used the same 5,959 prices and gave the same model. The batch
version got them in 19 calls.

All four classes accept such a function, and so do `ChebyshevSpline.AutoKnots`,
`ChebyshevSpline.WithSpecialPoints` and `ChebyshevTT.WithAutoOrder`. The compiler picks the right
version from your function.

| Build | Calls |
|---|---|
| Dense grid or TT-SVD | 1 |
| Spline with fixed node counts | 1 per piece |
| Slider | 1 for the pivot and 1 per slide |
| TT-Cross | 1 per step, with only the points it has not seen |
| Automatic node counts | 1 per grid, and up to 2 single points per accuracy check |
| `AutoKnots` | 1 per scan line, then up to 20 calls of 9 points for each possible kink on that line, then 1 per piece |

- A dense grid arrives in one call. Split it inside your function if memory is short.
- `AutoKnots` makes many small calls. With `|x - 0.37| + y` and 4 x 4 nodes it made 112 calls, and
  100 of them had only 9 points. If each call is slow to start, find the kinks with a cheaper
  function and pass them as `knots`.
- Your function may overwrite its input. If it does and then returns NaN or infinity, the point in
  the error message is wrong.
- A cheap formula gains little or nothing. Calling a C# function once per point costs almost no time.
- There is no `nWorkers` here, because your function decides.
- The `Function` property is null on such a model.
- A lambda that only throws, or a plain `null`, fits both kinds of function. Cast it to
  `Func<double[], double>` if the compiler reports an ambiguous call.

## Return several numbers per call

One pricing run often gives many numbers, such as one price per strike. `BuildOutputs` calls your
function once per node and builds one model per number:

```csharp
using MathNet.Numerics.Distributions;

double[] strikes = Enumerable.Range(0, 41).Select(i => 80.0 + i).ToArray();

double[] Smile(double[] x)
{
    var (spot, years, vol) = (x[0], x[1], x[2]);
    return Array.ConvertAll(strikes, strike =>
    {
        double d1 = (Math.Log(spot / strike) + (0.02 + vol * vol / 2) * years) / (vol * Math.Sqrt(years));
        double d2 = d1 - vol * Math.Sqrt(years);
        return spot * Normal.CDF(0, 1, d1) - strike * Math.Exp(-0.02 * years) * Normal.CDF(0, 1, d2);
    });
}

double[][] smileDomain = [[80, 120], [0.25, 2], [0.1, 0.4]];
ChebyshevApproximation[] models = ChebyshevApproximation.BuildOutputs(Smile, smileDomain, [13, 9, 9]);

double[] point = [100, 1, 0.2];
double[] prices = Array.ConvertAll(models, m => m.Eval(point));
double[] deltas = Array.ConvertAll(models, m => m.Eval(point, [1, 0, 0]));
ChebyshevApproximation strike100 = models[20];
```

This took 1,053 calls of `Smile`. Building each strike on its own takes 41 times as many. At 2,000
random points, no price was off by more than 0.001. Evaluating all 41 strikes at one point took 13 µs.

- Each model is an ordinary `ChebyshevApproximation`. You can slice, integrate, combine or save it
  like any other. `Function` is null, `NEvaluations` is 0, and `Build()` is not available.
- All models have the same grid, so choose node counts for the hardest output. Each model has its
  own `ErrorEstimate()`. Automatic node counts are not available here.
- The function must return the same number of values at every point. It may reuse its array, unless
  you use `nWorkers`.
- `nWorkers` and `progress` work as on the constructor. Progress counts calls.
- If your pricer takes many points per call, price the grid from `Nodes()` and give each output to
  [`FromValues()`](from-values.md).

## Progress reporting

Each report is the number of function evaluations made so far in the build. It goes up by one each time, also with `nWorkers`. If your function takes many points per call, there is one report per call, and the number goes up by the points in that call.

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

`ChebyshevTT` has no `nWorkers`. TT-Cross chooses each batch of points from the previous one, so it does not evaluate a whole grid at once. To use several threads, pass a function that [takes many points per call](#take-many-points-per-call). TT-Cross reports progress after each sweep and may stop before `maxSweeps`.

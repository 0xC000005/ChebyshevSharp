---
title: Changelog
---

# Changelog

All notable changes to ChebyshevSharp will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This page is release history, not a tutorial. Older entries may mention port
phases, parity tags, PyChebyshev, or MoCaX when those details were part of a
specific release. Current user guidance is organized in the tutorials, concepts,
how-to guides, and API reference.

## [Unreleased]

## [0.17.0] - 2027-01-02

### Upgrading

- Recompile code that builds tensor trains.
- Build tensor trains and models with automatic node counts again. Some could be wrong without a warning.
- Compute Sobol indices again. They now assume uniform inputs.

### Fixed

- **TT-Cross could report success with a fit that disagreed with a value it had already sampled.**
  On an 11 × 2 × 3 grid, one build sampled all 66 values and still returned 0 where the function
  is 1. A fit that meets the tolerance is now compared with every sampled value, without new calls to
  your function. If it disagrees, the sweeps go on from the worst point, or `BuildWarning` says that
  the tolerance was not met. Some builds need more sweeps and calls than before.
  A wrong fit can still pass: for a function with a kink, 33 of 100 seeds did, down from 51.
- **Automatic node counts could depend on the order of the inputs.** A polynomial in four inputs was
  accepted with an error of 1 in 8 of 24 orders. The two irregular check points now have coordinates
  that do not depend on each other, and they never fall on the edge of the domain. Node counts can
  change for some functions.
- **Automatic node counts grew for no reason beside a fixed axis with one node.** The constant term
  on that axis was counted as error, so a constant function reached `maxN` with a warning.
- **`ChebyshevSpline.Roots()` merged two real roots** on either side of a knot when they were closer
  than 1e-10 of the domain. Roots beside a knot are now kept when the spline has the same sign on
  both sides of the knot.
- **`+` and `-` accepted splines with different short pieces.** The ends were compared with the width
  of the domain. They are now compared with the width of each piece.
- **Integrals over a narrow part of a wide domain lost digits.** The integral of 1 over [0, 1] on the
  domain [0, 1e12] gave 0.99998. This affected all four classes.
- **A failed `SetOriginalFunctionValues()` left the model marked as built.** `Eval` then threw a
  `NullReferenceException`. The model now stays unbuilt and keeps its function.
- **A slider with one group lost small values beside a large pivot value.**
- The American option example gave wrong call prices near the top of its spot range. A call
  without dividends at spot 200 was worth 104.319, less than the 104.877 it must be worth at
  least, and its Gamma at 250 was 91. The value of waiting now continues in a straight line
  outside the range, and this call matches the European price from 40 to 250. A slope with the
  wrong sign is set to zero, so puts with many exercise dates stay correct at high spots. The
  published put prices are unchanged.
- In the same example, the number of exercise dates is set only in
  `AmericanOptionRequest.ExerciseSteps`. Each method also had its own setting, so a comparison
  could mix contracts. The quadrature order is no longer a setting, because a low one gave wrong
  prices: 2.16 instead of 6.08 with order 8. The default is now 201 nodes.
- The QLNet reference in that example works for small strikes. Its Gamma used a fixed step of 0.5.

### Added

- **Functions that take many points per call.** All four model classes, `AutoKnots`,
  `WithSpecialPoints` and `WithAutoOrder` also accept a `Func<double[,], double[]>`, with one point
  per row. This lets a tensor train use several threads, a GPU or a batch pricer. See
  [Take many points per call](parallel-build.md#take-many-points-per-call). Existing functions work
  as before, but a lambda that only throws, or a plain `null`, may now need a cast to
  `Func<double[], double>`.
  A TT-SVD build now also holds its grid points in memory: 8 bytes per input for each point.
- **Functions that return several numbers.** `ChebyshevApproximation.BuildOutputs` takes a function
  that returns a `double[]`, such as one price per strike. It calls the function once per node and
  returns one ordinary model per number. See
  [Return several numbers per call](parallel-build.md#return-several-numbers-per-call).
- **Points that a build must fit.** `ChebyshevTT.Build`, `ChebyshevTT.WithAutoOrder` and
  `ChebyshevApproximation.Build` with automatic node counts take `checkPoints`. Name a narrow peak
  there, because the built-in checks can miss it. `BuildWarning` is set if the model is still wrong at
  one of the points. See [Name the points that matter](tensor-train.md#name-the-points-that-matter).
- **Fit results you already have.** `ChebyshevApproximation.FromSamples(points, values, domain, degree)`
  fits a model to results at scattered points by least squares. It is only reliable near the samples. It
  sets `BuildWarning` when they are too few or leave parts of the domain empty. See
  [Fit existing results](from-values.md#fit-existing-results-at-scattered-points).
- **Solve for a function you do not have.** `ChebyshevApproximation.Basis(points)` returns the matrix
  that turns values on the grid into values or derivatives at any points. A model can now be
  made without a function: `new ChebyshevApproximation(domain, nNodes)`. See
  [Solve for a function](from-values.md#solve-for-a-function-you-do-not-have).
- **Ladders.** `EvalGrid(axes)` on all four classes evaluates every combination of one list of
  coordinates per input, such as spot and volatility. It is fast on `ChebyshevApproximation`. See
  [Ladders](advanced-usage.md#ladders).
- **Several derivatives at many points.** `EvalBatch(points, derivativeOrders)` on all four classes returns
  one row per point and one entry per order. On a tensor train the orders share most of the work, also in
  `EvalMulti`. The value and all first derivatives now take 2.1 instead of 20 microseconds per point
  with 5 dimensions, and 11 instead of 376 with 20. Single values are three to four times as fast on
  trains like these, and 0.05 to 0.1 microseconds slower on very small ones. See
  [Batch evaluation](tensor-train.md#batch-evaluation).
  A literal `null` or `[]` as the second argument of `EvalBatch` no longer compiles. Leave it out to
  get values.

### Changed

- **Recompute Sobol results.** `SobolIndices()` now treats every input as uniform on its domain, and
  knots no longer change the result. Indices and variances differ from 0.16.0 **without a compile
  error**. Pass your own distributions with `SobolIndices([...])` and the new `InputDistribution`. See
  [Adaptive Refinement](adaptive-refinement.md#use-your-own-input-distributions).
- **`ChebyshevTT.Reorder()` sets `BuildWarning`** when `maxRank` is too small to keep `tolerance` in
  the new order. The result was inaccurate without a sign.
- **`TotalBuildEvals` after `ChebyshevTT.WithAutoOrder()`** counts the calls of all its builds. It
  used to count only those of the build it returned.
- **`ChebyshevTT.Build()` and `WithAutoOrder()`** have a new optional argument, `checkPoints`.
  Recompile code that calls them.

### Documentation

- The error estimate is described as a signal, not a bound, and the fixed and automatic estimates
  are compared. An automatic build that reaches `maxN` returns the last grid, which is not always the
  best one.
- The callable bond page no longer calls its refined reference exact.
- The dynamic-programming page states the range and the error of each output. In the allocation
  example the second derivative is off by up to 7%, and more nodes do not help.

## [0.16.0] - 2027-01-01

### Upgrading

The four model classes now have the same calls. Recompile everything that uses the library.
Most old calls no longer compile, and the table below says what to write instead.

**.NET 8 is no longer supported**, because Microsoft ended its support in November 2026. Use .NET 10
or later, or stay on ChebyshevSharp 0.15.2.

These changes give other results or behave differently **without a compile error**:

- **Integrals with unsorted `dims` and explicit `bounds` were wrong.** The bounds went to the wrong
  dimensions. Recompute them.
- **Sobol variance** is now a probability variance. Divide old values by π^d for d dimensions, and
  for splines also by the domain volume. The indices of a spline with several pieces change too if
  the function has a large constant part, because small variation was lost. Compute those again.
- **`Roots()`** no longer reports an endpoint when the root lies just outside the domain.
- **`NNodes` and `Domain` of a reordered tensor train** follow your dimension order, like the points
  you pass in. They used to follow the storage order. `DimOrder` still gives that order.
- **`ChebyshevTT.GetEvaluationPoints()` after `Reorder()`** lists points in the same order as
  `ToDense()`. Values sampled on the old list gave a wrong model in `FromValues()`.
- **TT-Cross** finds better fits, and `Build` and `WithAutoOrder` use seed 0 by default, so results
  repeat. Values, ranks and evaluation counts differ from before, also for a fixed seed. Pass
  `seed: null` for a random start. A function with a kink can still pass with a bad fit and no
  warning: 51 of 100 seeds did in one test. Check such fits on separate points.
- **`ChebyshevTT.EvalMulti`** differentiates the interpolant exactly instead of using finite
  differences. Rounding error could swamp high-order mixed derivatives, and points near the domain
  edge were shifted inward.
- **`ChebyshevTT.FromValues`** raises its default rank limit from 10 to the largest node count when
  that is higher. A limit of 10 could be far less accurate than the requested tolerance.
- **Automatic node counts** could miss terms that vanish on the coarse grid in several inputs at
  once, and report a tiny error. Such functions now get larger grids. Other functions may need
  slightly more or fewer evaluations. Rebuild saved models if this may affect you.
- **`ErrorEstimate()` and `ErrorEstimatePerDim()`** use the larger of the last two coefficients. The
  estimate was close to zero for even and odd functions on some grids, whatever the true error. It is
  now higher for many smooth functions. For an automatic model it includes the error measured between
  the grid points, until the model is saved as `.pcb` or combined with another.
- **Builds print nothing.** They used to print progress by default. Use `progress`, `BuildWarning`
  and `CrossDiagnostics`.
- **Exceptions.** With `nWorkers`, an exception from your function or progress callback reaches you
  unchanged, not inside an `AggregateException`. `Load()` raises `InvalidDataException` for every
  invalid JSON file, where it could raise `JsonException` or `InvalidOperationException`.
  A dimension given twice in an integral is an error. It used to count once.
  `Slice` and `Extrude` of a tensor train throw `ArgumentException` for every invalid argument, like
  the other classes. They used to throw `ArgumentOutOfRangeException` or `InvalidOperationException`
  for some. A dense model with a null function throws when you create it, not in `Build()`.
- **Descriptors.** Partial integrals of a tensor train or slider start without one, like every other
  derived model. A reordered tensor train keeps it.
- **`AutoKnots` without a descriptor** leaves `Descriptor` null. It used to be an empty string.

| Old call | New call |
|---|---|
| **Building** | |
| `(x, data) => f(x)` as the function of a dense, spline or slider model, or of `GetOptimalN1` | `x => f(x)` |
| `model.Function(x, null)` | `model.Function(x)` |
| `numDimensions: 2` in constructors, `Nodes`, `FromValues`, `AutoKnots`, `WithSpecialPoints`, `WithAutoOrder` | leave it out. It is the length of `domain` |
| `additionalData: data` | capture the data: `x => Price(x, data)` |
| `GetAdditionalData()` | keep the data yourself |
| `Build(verbose: false)` | `Build()` |
| `verbose:` in `AutoKnots` and `WithAutoOrder` | leave it out |
| `new ChebyshevTT(..., nWorkers: 4)` | leave it out. It was ignored |
| `new ChebyshevSpline(..., deferBuild: true)` | leave it out. It did nothing |
| `AutoKnots(..., numNodes: n)`, `WithAutoOrder(..., numNodes: n)` | `nNodes: n` |
| `AutoKnots(..., maxOrderDerivative: 3)` | `maxDerivativeOrder: 3` |
| `WithAutoOrder(..., method: "greedy_swap")` | leave it out. There is one search |
| `tt.Build(method: "als")` | `tt.Build(method: "svd")` |
| `tt.RunCompletion()` | rebuild with a larger `maxRank` |
| **Evaluating** | |
| `VectorizedEval(point, new[] { 0, 0 })` | `Eval(point)` |
| `VectorizedEval(point, order)` | `Eval(point, order)` |
| `VectorizedEvalBatch(points, order)` | `EvalBatch(points, order)`, or `EvalBatch(points)` for values |
| `VectorizedEvalMulti(point, orders)` | `EvalMulti(point, orders)` |
| `tt.EvalBatch(points)` with `double[,]` | `tt.EvalBatch(points)` with `double[][]` |
| **Integrating** | |
| `(double)model.Integrate()` | `model.Integrate()` |
| `(double)model.Integrate(new[] { 0, 1 }, bounds)` over every dimension | `model.Integrate(bounds)`, in dimension order |
| `(ChebyshevTT)model.Integrate(new[] { 1 })` | `model.IntegrateOut(1)` |
| `(ChebyshevTT)model.Integrate(new[] { 1 }, new[] { (0.0, 0.5) })` | `model.IntegrateOut((1, 0.0, 0.5))` |
| **Slicing and extruding tensor trains** | |
| `tt.Slice(0, 0.5)` | `tt.Slice((0, 0.5))` |
| `tt.Extrude(1, (0.0, 1.0), 5)` | `tt.Extrude((1, new[] { 0.0, 1.0 }, 5))` |
| **Metadata** | |
| `SetDescriptor("text")` | `Descriptor = "text"` |
| `GetDescriptor()` | `Descriptor` |
| `IsConstructionFinished()` | `Built` |
| `GetMaxDerivativeOrder()` | `MaxDerivativeOrder` |
| `GetErrorThreshold()` | `ErrorThreshold` |
| `GetUsedNs()` on dense, slider and tensor-train models | `NNodes` |
| `int[] ns = spline.GetUsedNs()` | `int[][] ns = spline.GetUsedNs()`, one array per piece. Throws before `Build()` if the counts are automatic |
| `tt.LoadWarning` | remove it. `Load()` rejects files that it cannot read |
| `paths.Select(ChebyshevSpline.Load)` | `paths.Select(path => ChebyshevSpline.Load(path))`, also for dense models |

### Added

- `Eval(point)`, `Eval(point, order)`, `Eval(point, derivativeId)`, `EvalBatch(points, order)` and
  `EvalMulti(point, orders)` work on all four classes. New are batches on the slider, a derivative
  order in `Eval` and `EvalBatch` of a tensor train, and values of splines and sliders without an
  array of zeros.
- `Slice` and `Extrude` of a tensor train take several dimensions at once, like the other classes.
- Tensor trains differentiate up to `maxDerivativeOrder`. They used to stop at order 2.
- When your function returns NaN or infinity, the error names the point, and the build stops there.
- `Built`, `Descriptor` and `MaxDerivativeOrder` are properties of all four classes. `ToString()`
  shows the descriptor.
- `ChebyshevTT.CrossDiagnostics` says why a TT-Cross build stopped and how large the remaining
  error was at the grid points it checked. `BuildWarning` is set when the tolerance was missed.
- `FiniteHorizonBellmanModel.ClampedLookups` counts the next states that fell outside the state
  range, where the solver uses the value at the nearest edge. Both dynamic-programming examples
  print it.
- `Load(path, maxDerivativeOrder: 3)` sets the derivative limit of a dense
  model or spline.
  `.pcb` files don't store it, so a model built for third derivatives came back with a limit of 2.
- A symbol package is published with each release, so a debugger can step into the source.

### Changed

- **Breaking file format change.** JSON files for dense, spline and slider models no
  longer store nodes, weights or differentiation matrices, which are recalculated on
  load. A 200-node model shrinks from 784 KB to 4 KB. Releases up to 0.15.2 cannot read
  the new files. Use `.pcb` to share dense models and splines with them.
- Evaluation no longer uses native OpenBLAS. It uses Microsoft's managed
  `System.Numerics.Tensors` package, which also works on Arm Linux. Projects that
  used `BlasSharp` only through ChebyshevSharp must now reference it directly.
- Derivatives of dense models are faster, up to about 30 times on large grids, and
  concurrent evaluation of large grids no longer stalls on garbage collection.
  Values on some very large grids are slower. Results can differ by rounding.
- **Breaking change.** Models can be combined only if their domains agree up to rounding. A
  difference of 1e-13 on `[-1, 1]` is now rejected. Use the same bounds for both models.
- `ChebyshevTT.WithAutoOrder` has one search instead of two methods. It found better orders in
  tests. It runs on a finished model, so it needs two or three builds instead of one per trial.
- `ChebyshevSpline.AutoKnots` scans five lines per dimension when there are two or more
  inputs, and ignores kinks whose position depends on other inputs.
- `FiniteHorizonBellmanSolver` no longer computes derivatives it does not use. A test problem
  with 65 nodes solved about twice as fast.
- At a knot, `ChebyshevSpline` now returns derivatives along the other axes, from the
  right-hand piece. It used to refuse them, which blocked vega and theta at the strike.

### Removed

- `ChebyshevTT.Build(method: "als")` and `ChebyshevTT.RunCompletion()`. Both needed the full
  grid. Use `method: "svd"`, which is much faster there and about as accurate, or rebuild with
  a larger `maxRank`.
- Support for tensor-train files saved before 0.10.0.
- The `+pychebyshev.0.21.1` label in the assembly's informational version. The two libraries no
  longer follow each other version by version.

### Fixed

- Progress reports count every evaluation once and never go backwards. The count restarted in
  each round of an automatic build and in `AutoKnots`, left out accuracy checks, and could
  arrive out of order with `nWorkers`. `WithAutoOrder` counts sweeps over all its builds.
  .NET's `Progress<int>` can still reorder them in a console program. Implement
  `IProgress<int>` yourself to avoid that.
- **Breaking change.** `ChebyshevSpline.GetNumEvaluationPoints()` and `GetEvaluationPoints()` work
  before the spline is built, so you know where to sample for `SetOriginalFunctionValues()`. With automatic node
  counts they throw `InvalidOperationException` until `Build()` has run. The count used to be 0.
- `ChebyshevApproximation.SetOriginalFunctionValues()` says that the node counts are automatic
  instead of failing with an index error, and `ToString()` shows `auto` for them before `Build()`.
- **Breaking change.** `Build()` after `SetOriginalFunctionValues()` throws. It used to replace the
  supplied values.
- JSON files keep `BuildWarning` and, for tensor trains, `CrossDiagnostics`. A model that had
  missed its tolerance looked fine after loading.
- `ChebyshevTT.BuildWarning` is also set when `maxRank` is too small for the tolerance in
  `Build(method: "svd")` and `FromValues`.
- `Roots()`, `Minimize()` and `Maximize()` work for very small function values and on very
  wide domains. They could miss roots or return an endpoint. The minimum of a constant
  is no longer a rounding error inside the domain.
- `Slice()` and `IntegrateOut()` return exact zeros when everything cancels up to
  rounding. `Roots()` used to report roots of the noise that was left.
- `ChebyshevSlider` no longer gives wrong values when the function changes the array it is
  given. The pivot itself could move.
- The dynamic-programming examples use state ranges that cover the states they can reach.
  The stochastic-growth example printed wrong values and actions. Both now print exact
  values too, and the API reference says what happens outside the range.
- The American-option example compares every method on the same exercise dates and splits
  its integrals at the exercise boundary, so Gamma converges there. Its LSPI baseline no longer
  exercises for a zero payoff while it learns, which made its prices too low. Its page is rewritten.
- The fixed-rate bond example recommended a "Chebyshev" pricer that never used the library and
  only approximated an exponential. It now uses the exact cashflow formula with exact
  derivatives, and its page says that this bond needs no surrogate. One `--compare` mode replaces
  nine research modes.
- The callable-bond example's Dynamic Chebyshev pricer discounted with a wrong forward rate
  and was up to 2.8 points off. It now agrees with a 1,600-step tree to 0.005. The three-factor
  fit projected curves wrongly. Eleven approximations that failed even after these fixes are
  gone. So are the tangent, hybrid and 40-step risk shortcuts: the exact ladder in parallel is
  faster. One `--compare` mode replaces four research modes, and the page is rewritten.
- The documentation said that one evaluation costs the sum of the node counts. It costs their
  product: about 20 µs for five inputs and 307 µs for six, with 11 nodes each. The Greeks
  accuracy table, the convergence rate at a kink and the sample tensor-train output are now
  measured, and snippets that did not compile or threw are fixed. "Advanced Usage" is now
  "Evaluation Methods", and "Ergonomics" is now "Accessors and Metadata".
- `ChebyshevTT.WithAutoOrder` could return a smaller model that had missed the tolerance
  instead of an accurate one.
- `ChebyshevSpline.AutoKnots` puts knots on the kinks. They were on the nearest scan point,
  which limited accuracy. Neighbouring kinks no longer merge into one knot, and straight
  lines no longer get knots from rounding.
- Loading a small file that claims a huge node count no longer runs out of memory.
  Files that need more than 2 GB of differentiation matrices are refused.
- `ChebyshevTT.SobolIndices()` stays accurate when a function has a large constant
  offset. Indices could be wrong, or far above 1, once the offset was about
  10<sup>8</sup> times larger than the variation.
- `ChebyshevTT.Reorder()` keeps the accuracy of the fit when the rank cap is active.
  The error could grow several hundred times.
- A model from `Reorder(..., maxRank)` keeps that cap. Adding zero to it could change its
  values.
- `ChebyshevTT.ErrorEstimate()` scales with the function. It could be far too large when
  function values were small.
- `ChebyshevSpline.IntegrateOut()` works when automatic pieces
  have different node counts. Integrating over some of the axes used to throw.
- `Roots()` is accurate to rounding at high degree, and keeps close roots apart on
  narrow domains.
- `ChebyshevSpline.BuildWarning` reports automatic pieces that missed the error
  threshold.
- TT-Cross fits no longer depend on the size of the function values. Values near
  1e-16 could give a poor fit, and values near 1e160 could fail to build.
- A failed rebuild of a tensor train keeps the previous model and its build method.
- `.pcb` saves reject NaN and infinite values. They used to write a file that could not be loaded.
  A rejected save leaves an existing file unchanged. A failed write can leave a partial file.
- Evaluation, slicing and derivatives no longer return NaN with many nodes on a short interval,
  for example 128 nodes on `[0, 0.001]`, or on very wide domains.
- On very narrow intervals, a point near a node no longer returns the value at that node.
- A build throws when the interval is too narrow to hold that many different nodes.
- Mixed node counts such as `[null, 0]` are rejected when you create the model.
- `GetEvaluationPoints()` works on a dense model created with `deferBuild: true`. It used to fail
  with an index error.
- SVD builds, sums and roundings of tensor trains keep their accuracy for very small and very large
  values.
- TT-Cross keeps weak interactions when the tolerance is below 1e-12.
- Derived tensor trains keep the derivative limit. A sum or difference keeps
  the larger `maxRank`.
- `Extrude()` on a reordered tensor train rejects an axis that is out of range.
- Integrating a tensor train over an empty list of dimensions gives an independent model. Changing it
  in place used to change the original too.
- The total-order Sobol index of a very weak input is accurate. It used to lose digits below about 1e-10.
- `ChebyshevSpline.SobolIndices()` no longer throws on constant splines or reports rounding noise
  as variance when the function has a large constant offset.
- `ChebyshevSpline.Integrate(bounds)` no longer throws
  `InvalidOperationException` when the bounds cover a piece fully in one dimension and
  partially in another.

## [0.15.2] - 2026-06-05 — Documentation: case-study DP-lecture trim

### Documentation
- Trimmed the American-option case study's embedded continuous-state dynamic-programming
  lecture (~400 lines of general MDP / Bellman / value-and-policy-iteration / collocation
  theory) down to a short, problem-specific summary that cross-links the new "From MDPs to
  Chebyshev Collocation" primer. The empirical results, glossary, boundary picture, and
  Bellman diagnostics are unchanged.

## [0.15.1] - 2026-06-05 — Documentation: MDPs-to-collocation primer and citation fixes

### Documentation
- Added a conceptual primer, "From MDPs to Chebyshev Collocation," that builds the
  general-to-specific path — infinite-horizon MDPs and value/policy iteration, the move to
  finite-horizon continuous-state problems, the four ways to represent a value function (basis
  functions, regression, neural networks, discretisation), and a finite-difference vs
  Chebyshev-collocation comparison including the compute-once transition-kernel derivation — and
  cross-links it from the American-option case study. Adds foundational MDP / dynamic-programming /
  optimal-stopping references (Bellman, Bertsekas, Puterman, Sutton & Barto, Judd, Becker-Cheridito-Jentzen).
- Corrected documentation citations: fixed the author list of the Bermudan
  recombining-quadratures reference (Lim, Lee & Kim 2014), the Goreinov–Tyrtyshnikov
  2001 page range (47–51), and the Halperin QLBS year (2017); and added
  Homma & Saltelli (1996) for the total-order Sobol index, Goreinov et al. (2010)
  "How to Find a Good Submatrix" for the maxvol algorithm, and Zeron-Medina Laris &
  Ruiz (2021, arXiv:1911.10948) for the Orthogonal Chebyshev Sliding Technique
  ([#221](https://github.com/0xC000005/ChebyshevSharp/pull/221)).
- Corrected in-text method attributions: the total-order sensitivity index is now
  credited to Homma & Saltelli (1996) rather than Sobol alone, and the maxvol
  algorithm to Goreinov et al. (2010) rather than the 1997 concept paper.
- Added a scope note to the American-option case study clarifying that it implements
  the Dynamic Chebyshev *idea* (Chebyshev interpolation of the continuation value in
  a backward Bellman recursion) rather than the Glau–Mahlstedt–Pötz (2019)
  offline-moment algorithm.
- Clarified that `ChebyshevSlider` is related to, but not identical with, the
  PCA-coupled Orthogonal Chebyshev Sliding Technique.
- Fixed the `ChebyshevTT` error-estimation snippet so it compiles (single-argument
  delegate, self-contained domain and node arrays).
- Added benchmark-scope notes to the introduction and the American-option,
  callable-bond, and fixed-rate-bond case studies (reference machine and .NET
  version, single-run caveat, deterministic-vs-timing distinction, and what the
  timed path includes).

## [0.15.0] - 2026-06-03 — Continuous-state dynamic programming

### Added
- Added `ChebyshevSharp.DynamicProgramming`, a finite-horizon continuous-state
  Bellman-collocation API for one-dimensional state problems with discrete
  action grids.

### Examples
- Added `examples/ContinuousStateDynamicProgramming`, covering dynamic asset
  allocation and stochastic growth as non-option examples of the generic
  Bellman-collocation API.

### Documentation
- Clarified that the American-option case study uses QLNet finite difference
  and binomial engines as the numerical oracle, while QuantEcon
  `ContinuousDPs.jl` is a Bellman-collocation workflow reference rather than a
  direct American-option parity oracle.
- Added a Continuous-State Dynamic Programming how-to guide that presents the
  generic API before the finance-specific American-option case study and cites
  QuantEcon, `ContinuousDPs.jl`, CVXPortfolio, and PyPortfolioOpt as related
  documentation patterns.
- Reworked the documentation landing page as a reader-oriented hub with direct
  paths for tutorials, how-to guides, concepts, reference, common workflows, and
  case studies.
- Simplified the top navigation to `Docs`, `API`, `Release Notes`, and `GitHub`
  while keeping tutorial, how-to, concept, and reference landing pages available
  inside the documentation tree.
- Added the documentation math template used by the American-option tutorial so
  LaTeX formulas render consistently in the DocFX site.

### Tests
- Added a Dynamic Chebyshev Bellman expectation regression test for the
  Black-Scholes risk-neutral first-moment identity.
- Added regression tests for the generic finite-horizon Bellman solver, dynamic
  asset-allocation example pattern, stochastic-growth example pattern, input
  validation, and out-of-domain model evaluation.

### CI
- Added the continuous-state dynamic-programming console example to the
  validation workflow's runnable example gate.

## [0.14.0] - 2026-06-02 — American option Dynamic Chebyshev case study

### Examples
- Added `examples/AmericanOptionDynamicChebyshev`, a QLNet-backed American
  option case-study harness comparing finite-difference and binomial references,
  Longstaff-Schwartz regression simulation, Stanford-style LSPI, and a reusable
  Dynamic Chebyshev continuation-value model
  ([#216](https://github.com/0xC000005/ChebyshevSharp/issues/216),
  [#217](https://github.com/0xC000005/ChebyshevSharp/pull/217)).

### Tests
- Added finance regression tests for the American-option QLNet reference
  pricer, Longstaff-Schwartz baseline, LSPI baseline, and Dynamic Chebyshev
  solver
  ([#217](https://github.com/0xC000005/ChebyshevSharp/pull/217)).

### Documentation
- Added the American Option Dynamic Chebyshev case study with optimal-stopping
  formulas, continuation-value intuition, source-backed baseline discussion,
  reproducible commands, accuracy results, online speed evidence, and citations.

### Release
- Advanced package metadata to `0.14.0` and updated package validation to
  compare this release against `0.13.4`.

## [0.13.4] - 2026-05-25 — Callable bond risk clone case study

### Documentation
- Expanded the callable-bond case study with a risk-acceptance validation
  section, full-pillar DV01/PV01 evidence, anchored HDMR and factor-residual
  trials, state-dependent local-risk, exercise-moneyness residual, and dynamic
  short-rate-state evidence, then added the first risk-acceptable
  reference-semantics tree clone with parallel hybrid effective DV01
  acceleration, plus references for HDMR and dynamic Chebyshev methods for
  early-exercise products
  ([#209](https://github.com/0xC000005/ChebyshevSharp/issues/209),
  [#210](https://github.com/0xC000005/ChebyshevSharp/pull/210)).
- Added a callable fixed-rate bond case study that keeps a 65-dimensional
  request-level wrapper, uses QLNet's Hull-White tree callable-bond pricer as
  the reference, records naive TT/Slider failure evidence, and compares
  structured factor and embedded-option surrogate trials
  ([#207](https://github.com/0xC000005/ChebyshevSharp/issues/207),
  [#210](https://github.com/0xC000005/ChebyshevSharp/pull/210)).

### Examples
- Added a callable-bond risk-acceptance mode with full 60-pillar DV01 vector
  checks, product Greeks, mixed-term checks, and first full-pillar-aware HDMR
  diagnostics; added reference-semantics tree, lattice-tangent DV01, parallel
  hybrid DV01, and reduced-tree diagnostics
  ([#209](https://github.com/0xC000005/ChebyshevSharp/issues/209),
  [#210](https://github.com/0xC000005/ChebyshevSharp/pull/210)).
- Added `examples/CallableBondSurrogate`, including the QLNet-backed callable
  baseline, the full-dimensional public wrapper, naive surrogate discovery, and
  structured-alternatives evidence modes
  ([#207](https://github.com/0xC000005/ChebyshevSharp/issues/207),
  [#210](https://github.com/0xC000005/ChebyshevSharp/pull/210)).

### Release
- Advanced package metadata to `0.13.4` and updated package validation to
  compare this release against `0.13.3`.

## [0.13.3] - 2026-05-13 — High-dimensional documentation examples

This patch release packages high-dimensional documentation improvements for
`ChebyshevSlider` and `ChebyshevTT`. It does not intentionally change public API
or numerical behavior.

### Documentation
- Added `examples/SliderPartitionValidation`, a runnable 8D Slider example that
  compares a correct pairwise partition against an intentionally weak singleton
  partition and shows why held-out validation matters
  ([#185](https://github.com/0xC000005/ChebyshevSharp/issues/185),
  [#188](https://github.com/0xC000005/ChebyshevSharp/pull/188)).
- Expanded the Slider guide with a pivot/slide mental model, a practical
  partition-selection workflow, and held-out validation code for detecting
  missing cross-group interactions.
- Improved the Tensor Train guide with a core-chain mental model, a complete
  first example that builds, evaluates, validates, and prints ranks/compression,
  plus a TT-Cross acceptance checklist and troubleshooting table.

### CI
- Runs the .NET 10 xUnit suite with VSTest parallelization disabled because
  existing verbose-output tests capture `Console.Out`; this avoids
  nondeterministic writer-disposal failures in CI while preserving full test
  coverage.

### Release
- Advanced package metadata to `0.13.3` and updated package validation to
  compare this release against `0.13.2`.

## [0.13.2] - 2026-05-11 — Slider high-dimensional diagnostic overflow fix

This patch release fixes a `ChebyshevSlider` overflow in high-dimensional
partitioned builds and publishes the documentation navigation improvements
merged after `0.13.1`.

### Fixed
- `ChebyshevSlider.Build()` no longer overflows full-grid diagnostic arithmetic
  for high-dimensional partitioned sliders whose per-slide grids are tractable
  ([#182](https://github.com/0xC000005/ChebyshevSharp/issues/182),
  [#183](https://github.com/0xC000005/ChebyshevSharp/pull/183)).
- `ChebyshevSlider.ToString()` now reports oversized full-tensor comparisons
  without throwing for valid slider decompositions
  ([#183](https://github.com/0xC000005/ChebyshevSharp/pull/183)).

### Documentation
- Improved documentation-site navigation by promoting release notes, adding a
  project-links page, exposing a top-level GitHub repository link, and adding
  footer links for GitHub, NuGet, issues, release notes, and contributing
  ([#181](https://github.com/0xC000005/ChebyshevSharp/pull/181)).

### Release
- Advanced package metadata to `0.13.2` and updated package validation to
  compare this release against `0.13.1`.

## [0.13.1] - 2026-05-08 — Documentation audit completion

This patch release packages the post-`0.13.0` documentation audit. It does not
intentionally change public APIs or numerical behavior.

### Documentation
- Completed the post-`0.13.0` public documentation audit across identity and
  provenance framing, citation support, navigation, class selection,
  dense/spline/slider/Tensor Train workflows, algebra and calculus, persistence,
  validation, contributing, API XML comments, and runnable examples
  ([#151](https://github.com/0xC000005/ChebyshevSharp/pull/151),
  [#153](https://github.com/0xC000005/ChebyshevSharp/pull/153),
  [#155](https://github.com/0xC000005/ChebyshevSharp/pull/155),
  [#157](https://github.com/0xC000005/ChebyshevSharp/pull/157),
  [#159](https://github.com/0xC000005/ChebyshevSharp/pull/159),
  [#161](https://github.com/0xC000005/ChebyshevSharp/pull/161),
  [#163](https://github.com/0xC000005/ChebyshevSharp/pull/163),
  [#165](https://github.com/0xC000005/ChebyshevSharp/pull/165),
  [#167](https://github.com/0xC000005/ChebyshevSharp/pull/167),
  [#169](https://github.com/0xC000005/ChebyshevSharp/pull/169),
  [#171](https://github.com/0xC000005/ChebyshevSharp/pull/171),
  [#173](https://github.com/0xC000005/ChebyshevSharp/pull/173),
  [#175](https://github.com/0xC000005/ChebyshevSharp/pull/175)).
- Added a docs-site Examples page and updated the runnable console examples to
  print accuracy checks against their original functions
  ([#175](https://github.com/0xC000005/ChebyshevSharp/pull/175)).
- Added a repository-root changelog entry point so GitHub users can find release
  history without first opening the documentation site
  ([#176](https://github.com/0xC000005/ChebyshevSharp/issues/176)).
- Finalized the persistent documentation-audit ledger so future audit cycles
  know that the current public documentation queue has been covered and should
  open a new issue for newly added or materially changed docs surfaces
  ([#179](https://github.com/0xC000005/ChebyshevSharp/pull/179)).

### Release
- Advanced package metadata to `0.13.1` and updated package validation to compare
  this release against `0.13.0`.

## [0.13.0] - 2026-05-08 — Audit-driven correctness and validation hardening

This release collects the post-0.12.0 audit fixes. It is primarily a
backward-compatible correctness release, but users may see stricter exceptions
for invalid inputs that were previously accepted, extrapolated, or surfaced as
implementation-level exceptions.

The summary sections below describe user-visible impact. The traceability
inventories at the end of this release section cover the 83 audit pull requests
merged after `v0.12.0`, this release-preparation pull request, and the 35 issues
closed in the post-0.12.0 release window.

### Upgrade Notes
- No public APIs were intentionally removed in this release.
- Invalid domains, dimensions, scalar controls, derivative orders, malformed
  load data, and out-of-domain evaluation points may now throw earlier with
  public argument exceptions instead of producing extrapolated values,
  inconsistent state, or lower-level runtime exceptions.

### Changed
- Public evaluation now rejects out-of-domain points across dense, spline,
  slider, and Tensor Train interpolants instead of silently extrapolating
  ([#74](https://github.com/0xC000005/ChebyshevSharp/pull/74),
  [#76](https://github.com/0xC000005/ChebyshevSharp/pull/76)).
- Public scalar algebra now rejects `NaN`, infinity, zero divisors, and null
  operands consistently before producing invalid interpolant state
  ([#129](https://github.com/0xC000005/ChebyshevSharp/pull/129),
  [#131](https://github.com/0xC000005/ChebyshevSharp/pull/131)).
- Runtime evaluation, derivative registries, and serialized derivative metadata
  now enforce configured `maxDerivativeOrder` bounds
  ([#123](https://github.com/0xC000005/ChebyshevSharp/pull/123),
  [#125](https://github.com/0xC000005/ChebyshevSharp/pull/125)).
- NuGet package validation now compares this release against `0.12.0`.

### Fixed
- Adaptive auto-N construction now validates off-grid convergence more robustly,
  rejects non-finite validation samples, and commits rebuilt approximation state
  only after the full adaptive loop succeeds
  ([#41](https://github.com/0xC000005/ChebyshevSharp/pull/41),
  [#147](https://github.com/0xC000005/ChebyshevSharp/pull/147)).
- Dense, spline, slider, and Tensor Train builders now reject non-finite build
  values and invalid numeric controls earlier, with public argument exceptions
  instead of delayed internal failures.
- `ChebyshevSpline.Build()`, `ChebyshevSlider.Build()`, and adaptive
  `ChebyshevApproximation.Build()` now publish replacement state atomically, so
  failed rebuilds preserve the previous built interpolant
  ([#143](https://github.com/0xC000005/ChebyshevSharp/pull/143),
  [#145](https://github.com/0xC000005/ChebyshevSharp/pull/145),
  [#147](https://github.com/0xC000005/ChebyshevSharp/pull/147)).
- Public state accessors now return snapshots rather than mutable live arrays,
  including domains, node counts, tensor values, special points, cached
  evaluation points, and result wrapper records
  ([#75](https://github.com/0xC000005/ChebyshevSharp/pull/75),
  [#77](https://github.com/0xC000005/ChebyshevSharp/pull/77),
  [#78](https://github.com/0xC000005/ChebyshevSharp/pull/78),
  [#79](https://github.com/0xC000005/ChebyshevSharp/pull/79),
  [#80](https://github.com/0xC000005/ChebyshevSharp/pull/80),
  [#81](https://github.com/0xC000005/ChebyshevSharp/pull/81),
  [#82](https://github.com/0xC000005/ChebyshevSharp/pull/82)).
- JSON and `.pcb` loaders now reject malformed dimensions, tensor lengths,
  oversized binary declarations, invalid spline/slider/TT state, and legacy TT
  dimension metadata before materializing inconsistent objects
  ([#72](https://github.com/0xC000005/ChebyshevSharp/pull/72),
  [#117](https://github.com/0xC000005/ChebyshevSharp/pull/117),
  [#141](https://github.com/0xC000005/ChebyshevSharp/pull/141)).
- `ChebyshevSpline.SobolIndices()` now includes between-piece variance and
  interval-membership interactions instead of only aggregating independent
  per-piece Sobol energies ([#84](https://github.com/0xC000005/ChebyshevSharp/pull/84)).
- `ChebyshevSpline.AutoKnots()` now validates public inputs before scanning the
  user function ([#86](https://github.com/0xC000005/ChebyshevSharp/pull/86)).
- Spline calculus and batch evaluation now reject derivative requests at knot
  boundaries and handle jump root detection more consistently.
- Tensor Train validation now rejects zero-dimensional grids, invalid auto-order
  inputs, invalid round tolerances, non-finite build values, and build calls
  without a source function at the public boundary
  ([#121](https://github.com/0xC000005/ChebyshevSharp/pull/121),
  [#127](https://github.com/0xC000005/ChebyshevSharp/pull/127),
  [#135](https://github.com/0xC000005/ChebyshevSharp/pull/135)).
- Tensor Train lifecycle and ownership fixes preserve unbuilt clone state,
  isolate extrusion/slicing result cores from source cores, and repair reduced
  QR handling for wide matrices
  ([#137](https://github.com/0xC000005/ChebyshevSharp/pull/137),
  [#139](https://github.com/0xC000005/ChebyshevSharp/pull/139)).
- Deferred construction, integration results, slider derived results, fixture
  generation, and legacy JSON migration fixtures now preserve their intended
  construction and metadata contracts.

### Documentation
- README and docs now distinguish value-only evaluation benchmarks from
  price-plus-Greeks benchmarks and record benchmark provenance
  ([#107](https://github.com/0xC000005/ChebyshevSharp/pull/107),
  [#109](https://github.com/0xC000005/ChebyshevSharp/pull/109),
  [#111](https://github.com/0xC000005/ChebyshevSharp/pull/111)).
- Package snippets and current guides now use C# API names and document JSON
  plus portable `.pcb` serialization ([#113](https://github.com/0xC000005/ChebyshevSharp/pull/113)).
- DocFX API metadata is generated into ignored build output instead of tracked
  source files, preventing local source-path churn during docs verification
  ([#88](https://github.com/0xC000005/ChebyshevSharp/pull/88)).

### CI and Security
- GitHub Actions are pinned to full-length commit SHAs, DocFX and Stryker tool
  versions are pinned, and the SDK matrix explicitly selects the requested SDK
  ([#90](https://github.com/0xC000005/ChebyshevSharp/pull/90),
  [#103](https://github.com/0xC000005/ChebyshevSharp/pull/103),
  [#105](https://github.com/0xC000005/ChebyshevSharp/pull/105)).
- CI now audits transitive NuGet dependencies across target frameworks and
  keeps main branch merges behind required test and Codecov patch gates
  ([#115](https://github.com/0xC000005/ChebyshevSharp/pull/115)).

### Complete PR Inventory
- Release metadata and changelog:
  [#148](https://github.com/0xC000005/ChebyshevSharp/pull/148).
- Documentation, community, and benchmarks:
  [#30](https://github.com/0xC000005/ChebyshevSharp/pull/30),
  [#31](https://github.com/0xC000005/ChebyshevSharp/pull/31),
  [#32](https://github.com/0xC000005/ChebyshevSharp/pull/32),
  [#44](https://github.com/0xC000005/ChebyshevSharp/pull/44),
  [#88](https://github.com/0xC000005/ChebyshevSharp/pull/88),
  [#101](https://github.com/0xC000005/ChebyshevSharp/pull/101),
  [#107](https://github.com/0xC000005/ChebyshevSharp/pull/107),
  [#109](https://github.com/0xC000005/ChebyshevSharp/pull/109),
  [#111](https://github.com/0xC000005/ChebyshevSharp/pull/111),
  [#113](https://github.com/0xC000005/ChebyshevSharp/pull/113).
- CI, dependency, package, and security gates:
  [#33](https://github.com/0xC000005/ChebyshevSharp/pull/33),
  [#34](https://github.com/0xC000005/ChebyshevSharp/pull/34),
  [#90](https://github.com/0xC000005/ChebyshevSharp/pull/90),
  [#103](https://github.com/0xC000005/ChebyshevSharp/pull/103),
  [#105](https://github.com/0xC000005/ChebyshevSharp/pull/105),
  [#115](https://github.com/0xC000005/ChebyshevSharp/pull/115),
  [#117](https://github.com/0xC000005/ChebyshevSharp/pull/117).
- `ChebyshevApproximation`, adaptive build, and evaluation validation:
  [#35](https://github.com/0xC000005/ChebyshevSharp/pull/35),
  [#38](https://github.com/0xC000005/ChebyshevSharp/pull/38),
  [#41](https://github.com/0xC000005/ChebyshevSharp/pull/41),
  [#43](https://github.com/0xC000005/ChebyshevSharp/pull/43),
  [#45](https://github.com/0xC000005/ChebyshevSharp/pull/45),
  [#46](https://github.com/0xC000005/ChebyshevSharp/pull/46),
  [#62](https://github.com/0xC000005/ChebyshevSharp/pull/62),
  [#63](https://github.com/0xC000005/ChebyshevSharp/pull/63),
  [#64](https://github.com/0xC000005/ChebyshevSharp/pull/64),
  [#71](https://github.com/0xC000005/ChebyshevSharp/pull/71),
  [#74](https://github.com/0xC000005/ChebyshevSharp/pull/74),
  [#76](https://github.com/0xC000005/ChebyshevSharp/pull/76),
  [#77](https://github.com/0xC000005/ChebyshevSharp/pull/77),
  [#81](https://github.com/0xC000005/ChebyshevSharp/pull/81),
  [#147](https://github.com/0xC000005/ChebyshevSharp/pull/147).
- Core numerical tests and fixture provenance:
  [#36](https://github.com/0xC000005/ChebyshevSharp/pull/36),
  [#37](https://github.com/0xC000005/ChebyshevSharp/pull/37),
  [#39](https://github.com/0xC000005/ChebyshevSharp/pull/39),
  [#40](https://github.com/0xC000005/ChebyshevSharp/pull/40),
  [#93](https://github.com/0xC000005/ChebyshevSharp/pull/93),
  [#95](https://github.com/0xC000005/ChebyshevSharp/pull/95),
  [#97](https://github.com/0xC000005/ChebyshevSharp/pull/97),
  [#99](https://github.com/0xC000005/ChebyshevSharp/pull/99).
- `ChebyshevSpline` validation, calculus, Sobol, and rebuild lifecycle:
  [#47](https://github.com/0xC000005/ChebyshevSharp/pull/47),
  [#52](https://github.com/0xC000005/ChebyshevSharp/pull/52),
  [#53](https://github.com/0xC000005/ChebyshevSharp/pull/53),
  [#54](https://github.com/0xC000005/ChebyshevSharp/pull/54),
  [#55](https://github.com/0xC000005/ChebyshevSharp/pull/55),
  [#56](https://github.com/0xC000005/ChebyshevSharp/pull/56),
  [#57](https://github.com/0xC000005/ChebyshevSharp/pull/57),
  [#59](https://github.com/0xC000005/ChebyshevSharp/pull/59),
  [#60](https://github.com/0xC000005/ChebyshevSharp/pull/60),
  [#78](https://github.com/0xC000005/ChebyshevSharp/pull/78),
  [#84](https://github.com/0xC000005/ChebyshevSharp/pull/84),
  [#86](https://github.com/0xC000005/ChebyshevSharp/pull/86),
  [#143](https://github.com/0xC000005/ChebyshevSharp/pull/143).
- `ChebyshevSlider` validation, derived results, ownership, and rebuild lifecycle:
  [#48](https://github.com/0xC000005/ChebyshevSharp/pull/48),
  [#51](https://github.com/0xC000005/ChebyshevSharp/pull/51),
  [#68](https://github.com/0xC000005/ChebyshevSharp/pull/68),
  [#69](https://github.com/0xC000005/ChebyshevSharp/pull/69),
  [#70](https://github.com/0xC000005/ChebyshevSharp/pull/70),
  [#79](https://github.com/0xC000005/ChebyshevSharp/pull/79),
  [#145](https://github.com/0xC000005/ChebyshevSharp/pull/145).
- `ChebyshevTT` validation, rank controls, load state, clone state, and core ownership:
  [#42](https://github.com/0xC000005/ChebyshevSharp/pull/42),
  [#49](https://github.com/0xC000005/ChebyshevSharp/pull/49),
  [#50](https://github.com/0xC000005/ChebyshevSharp/pull/50),
  [#65](https://github.com/0xC000005/ChebyshevSharp/pull/65),
  [#66](https://github.com/0xC000005/ChebyshevSharp/pull/66),
  [#67](https://github.com/0xC000005/ChebyshevSharp/pull/67),
  [#75](https://github.com/0xC000005/ChebyshevSharp/pull/75),
  [#121](https://github.com/0xC000005/ChebyshevSharp/pull/121),
  [#127](https://github.com/0xC000005/ChebyshevSharp/pull/127),
  [#135](https://github.com/0xC000005/ChebyshevSharp/pull/135),
  [#137](https://github.com/0xC000005/ChebyshevSharp/pull/137),
  [#139](https://github.com/0xC000005/ChebyshevSharp/pull/139),
  [#141](https://github.com/0xC000005/ChebyshevSharp/pull/141).
- Shared public validation, file boundaries, result wrappers, and algebra contracts:
  [#58](https://github.com/0xC000005/ChebyshevSharp/pull/58),
  [#72](https://github.com/0xC000005/ChebyshevSharp/pull/72),
  [#80](https://github.com/0xC000005/ChebyshevSharp/pull/80),
  [#82](https://github.com/0xC000005/ChebyshevSharp/pull/82),
  [#119](https://github.com/0xC000005/ChebyshevSharp/pull/119),
  [#123](https://github.com/0xC000005/ChebyshevSharp/pull/123),
  [#125](https://github.com/0xC000005/ChebyshevSharp/pull/125),
  [#129](https://github.com/0xC000005/ChebyshevSharp/pull/129),
  [#131](https://github.com/0xC000005/ChebyshevSharp/pull/131),
  [#133](https://github.com/0xC000005/ChebyshevSharp/pull/133).

### Resolved Issue Inventory
- Public evaluation and ownership audit:
  [#61](https://github.com/0xC000005/ChebyshevSharp/issues/61),
  [#73](https://github.com/0xC000005/ChebyshevSharp/issues/73).
- Spline correctness and validation:
  [#83](https://github.com/0xC000005/ChebyshevSharp/issues/83),
  [#85](https://github.com/0xC000005/ChebyshevSharp/issues/85),
  [#142](https://github.com/0xC000005/ChebyshevSharp/issues/142).
- Documentation, CI, security, package, and branch-protection work:
  [#87](https://github.com/0xC000005/ChebyshevSharp/issues/87),
  [#89](https://github.com/0xC000005/ChebyshevSharp/issues/89),
  [#91](https://github.com/0xC000005/ChebyshevSharp/issues/91),
  [#102](https://github.com/0xC000005/ChebyshevSharp/issues/102),
  [#104](https://github.com/0xC000005/ChebyshevSharp/issues/104),
  [#106](https://github.com/0xC000005/ChebyshevSharp/issues/106),
  [#108](https://github.com/0xC000005/ChebyshevSharp/issues/108),
  [#110](https://github.com/0xC000005/ChebyshevSharp/issues/110),
  [#112](https://github.com/0xC000005/ChebyshevSharp/issues/112),
  [#114](https://github.com/0xC000005/ChebyshevSharp/issues/114),
  [#116](https://github.com/0xC000005/ChebyshevSharp/issues/116).
- Test precision, fixture provenance, and stale tooling:
  [#92](https://github.com/0xC000005/ChebyshevSharp/issues/92),
  [#94](https://github.com/0xC000005/ChebyshevSharp/issues/94),
  [#96](https://github.com/0xC000005/ChebyshevSharp/issues/96),
  [#98](https://github.com/0xC000005/ChebyshevSharp/issues/98),
  [#100](https://github.com/0xC000005/ChebyshevSharp/issues/100).
- Shared validation, file boundaries, derivative bounds, and algebra contracts:
  [#118](https://github.com/0xC000005/ChebyshevSharp/issues/118),
  [#122](https://github.com/0xC000005/ChebyshevSharp/issues/122),
  [#124](https://github.com/0xC000005/ChebyshevSharp/issues/124),
  [#128](https://github.com/0xC000005/ChebyshevSharp/issues/128),
  [#130](https://github.com/0xC000005/ChebyshevSharp/issues/130),
  [#132](https://github.com/0xC000005/ChebyshevSharp/issues/132).
- Tensor Train validation, rounding, lifecycle, load-state, and ownership:
  [#120](https://github.com/0xC000005/ChebyshevSharp/issues/120),
  [#126](https://github.com/0xC000005/ChebyshevSharp/issues/126),
  [#134](https://github.com/0xC000005/ChebyshevSharp/issues/134),
  [#136](https://github.com/0xC000005/ChebyshevSharp/issues/136),
  [#138](https://github.com/0xC000005/ChebyshevSharp/issues/138),
  [#140](https://github.com/0xC000005/ChebyshevSharp/issues/140).
- Exception-safe rebuild lifecycle:
  [#144](https://github.com/0xC000005/ChebyshevSharp/issues/144),
  [#146](https://github.com/0xC000005/ChebyshevSharp/issues/146).

## [0.12.0] - 2026-05-02 — Quality and documentation hardening ([#25](https://github.com/0xC000005/ChebyshevSharp/pull/25), [#26](https://github.com/0xC000005/ChebyshevSharp/pull/26), [#27](https://github.com/0xC000005/ChebyshevSharp/pull/27), [#28](https://github.com/0xC000005/ChebyshevSharp/pull/28))

### Added
- Shared tensor-shape arithmetic guards now cover dense construction, serialization, slicing/extrusion, axis kernels, slider diagnostics, and Tensor Train materialization paths.
- Deterministic FsCheck property tests cover batch-vs-loop evaluation, save/load preservation, extrude/slice recovery, algebra identities, and TT reorder preservation.
- Stryker.NET mutation testing configuration plus a scheduled/manual mutation workflow target high-risk numerical files.
- Runnable examples: `examples/QuickStart` and `examples/TensorTrainHighDim`.
- Documentation pages for class selection, testing and validation, and citations.
- Root `CONTRIBUTING.md`, docs-site contributor guide, and GitHub PR template with coverage and mutation-testing expectations.

### Changed
- CI now validates formatting, analyzer build, package validation, tests with coverage, Codecov patch coverage, and DocFX documentation.
- User documentation is organized around tutorials, how-to guides, concepts, and reference material.
- README and package metadata now reflect PyChebyshev v0.21.1 parity and available `ChebyshevTT` functionality.
- Mathematical docs now state the Type I node convention, explain how it differs from MoCaX/Ruiz--Zeron Lobatto grids, and clarify the Chebyshev-weighted meaning of `SobolIndices()`.
- `SobolIndices()` now uses a scale-relative numerical-noise floor instead of a fixed absolute variance cutoff, preserving legitimate low-amplitude sensitivity signals.
- `ChebyshevTT.SobolIndices()` now contracts nonconstant coefficient energy directly instead of subtracting nearly equal total and constant energies, avoiding cancellation for functions such as `1 + eps * x`.

### Fixed
- Tensor-size and byte-size products now fail fast with clear overflow errors instead of wrapping fixed-width arithmetic.
- Tensor Train documentation now warns that TT-Cross can be feasible while dense-grid materialization is intentionally guarded.
- Stale documentation claims about Slider calculus and TT extrusion/slicing/arithmetic availability were corrected.

## [0.11.1] - 2026-05-01 — TT high-dimensional overflow fix ([#23](https://github.com/0xC000005/ChebyshevSharp/issues/23))

### Fixed
- `ChebyshevTT.Build(method: "cross")` no longer overflows rank-cap arithmetic or cache keys for high-dimensional grids such as `N=35`, `n=7`.
- `ChebyshevTT` full-grid diagnostics no longer wrap fixed-width integer products for large tensor shapes.
- Full-grid materialization paths now fail with clear overflow errors when the dense Chebyshev grid is too large.

### CI
- Added Codecov patch coverage policy for PRs.

## [0.11.0] - 2026-04-29 — Phase 7: catch-up to PyChebyshev v0.21.1

Bundles upstream PyChebyshev v0.21.0 + v0.21.1 into one cohesive post-port maintenance
release. Parity tag advances 0.20.1 → 0.21.1.

### Added
- `ChebyshevSlider.Roots(dim, fixedDims)` / `Minimize` / `Maximize`
- `ChebyshevTT.Roots(dim, fixedDims)` / `Minimize` / `Maximize`
- `ChebyshevTT.SobolIndices()` — TT-native O(d·n·r²), no dense materialization

### Fixed
- `ChebyshevTT.GetEvaluationPoints` returns user-frame columns (was storage-frame)
- `ChebyshevTT.EvalMulti` race condition: refactored to use non-mutating `EvalStorageFrame` helper
- `ChebyshevTT.InnerProduct` now throws `ArgumentException` on `_dimOrder` mismatch (was silent wrong result)
- `ChebyshevTT.Integrate` error messages reference user-frame dim indices (was storage-frame)
- `Algebra.CheckCompatible` uses numerical tolerance (`np.allclose`-style) on `Domain[d]` (was exact `SequenceEqual`)

### Performance
- `VectorizedEvalBatch` hoists differentiation-matrix matmul outside per-point loop for non-zero derivative orders
- `Calculus.Optimize1D` uses single vectorized barycentric evaluation over all candidates

### Test count: 1103 → ~1113 (+10)

Phase 7 coverage gap fillers: 10 tests in `Phase7CoverageGapTests.cs` (defensive paths, edge cases).

## [0.10.0] - 2026-04-29 — PyChebyshev parity v0.20.1

### Build performance (from PyChebyshev v0.19.0)

- `nWorkers` ctor kwarg on all four classes (`int?`): `null` (default) = sequential; `-1` = `Environment.ProcessorCount`; positive int = pool size.
- `IProgress<int>` ctor kwarg on all four classes: per-evaluation in Approx/Spline/Slider; per-sweep in TT.
- Thread-safety contract: when `nWorkers` is non-null, the user-supplied function may be invoked concurrently from multiple threads. Functions that capture mutable state must use locks or external synchronization, or pass `nWorkers: null`.
- TT accepts `nWorkers` for API symmetry but ignores it: TT-Cross is adaptive sampling, not pre-grid evaluation.

### Adaptive refinement (from PyChebyshev v0.20.0 + v0.20.1)

- `ChebyshevSpline.AutoKnots(...)` static factory: auto-place knots at function kinks via curvature-spike scan. Defaults: `thresholdFactor=5.0`, `maxKnotsPerDim=5`, `nScanPoints=200`.
- `SobolIndices()` instance method on `ChebyshevApproximation` and `ChebyshevSpline`: variance decomposition from spectral Chebyshev coefficients. Returns new `SobolResult` record (`FirstOrder`, `TotalOrder`, `Variance`). No Monte Carlo, no extra evaluations.
- `ChebyshevTT.WithAutoOrder(...)` static factory: heuristic dim ordering to minimize TT rank. Methods: `"greedy_swap"` (deterministic) and `"random"` (seeded).
- `ChebyshevTT.Reorder(newOrder, maxRank?, tolerance?)` instance method: TT-swap-based realignment via adjacent-axis SVDs in coefficient space.
- `ChebyshevTT.DimOrder` read-only property: storage permutation, identity by default.
- All TT public methods now thread `_dimOrder` correctly: `Eval`, `EvalBatch`, `EvalMulti`, `Slice`, `Extrude`, `ToDense`, partial `Integrate`, unary algebra. Binary algebra (`+`, `-`) requires matching `_dimOrder` and throws `ArgumentException` with a hint at `Reorder` on mismatch.

### JSON migration

- `ChebyshevTT` save format bumped to `"jsonVersion": 2` with new `"dimOrder"` field.
- v0.9.0 and earlier files load with identity `dimOrder` backfilled.

### Skipped (Python-only ergonomic features)

- `plot_convergence`, `plot_1d`, `plot_2d_surface`, `plot_2d_contour` (matplotlib helpers). Documented under "Python-only ergonomic features."

### Internal

- New `Internal/ParallelBuild.cs` — `NormalizeNWorkers`, `EvaluateInParallel`.
- New `Internal/Sensitivity.cs` — `ChebyshevCoefficientsND`, `ComputeSobolFromCoeffs`.
- `Internal/TensorTrainAlgebra.cs` extended with `TtSwapAdjacent` (coefficient-space adjacent-axis swap via SVD).

### Submodule and parity

- Submodule `ref/PyChebyshev` bumped from v0.18.0 to v0.20.1 (15 commits).
- `<PyChebyshevParity>` advances 0.17.0 → 0.20.1 (Phase 5's deliberate non-monotonic drop is now corrected forward; Phase 6 ships everything between v0.18 and v0.20.1).
- This is the **final phase** of the v0.20.1 port: ChebyshevSharp is feature-complete against PyChebyshev v0.20.1 modulo the deliberately skipped matplotlib plotting helpers.

### Test count: 946 → 1018 (+72)

Phase 6 fan-out: 17 tests in `BuildPerfTests.cs` (nWorkers normalization + parallel parity + progress reporting), 12 tests in `SobolIndicesTests.cs` (variance decomposition), 10 tests in `AutoKnotsTests.cs` (knot discovery), 18 tests in `TtAutoOrderTests.cs` (heuristic dim reordering + reorder + JSON migration), 11 tests in `TtDimOrderTests.cs` (full _dimOrder threading surface + binary algebra type checking + identity shortcut); 4 regression tests for hardened integration bounds + other edge cases.

See [PR #21](https://github.com/0xC000005/ChebyshevSharp/pull/21) for the full diff.

## [0.9.0] - 2026-04-28

### Added — Integrate Everywhere

- `ChebyshevSlider.Integrate(int[]? dims = null, (double lo, double hi)[]? bounds = null)` — full + partial integration via the closed-form sliding-decomposition. Returns a scalar (boxed in `object`) on full integration; a `ChebyshevSlider` over surviving dims on partial integration.
- `ChebyshevTT.Integrate(int[]? dims = null, (double lo, double hi)[]? bounds = null)` — full + partial integration via Fejér-1 quadrature contraction into each integrated core's node axis (after coefficient→value core conversion). Works for all three TT build methods (`cross`, `svd`, `als`).
- New internal helpers in `Internal/Calculus.cs`: `SliderPartitionIntersect`, `IntegrateTtAlongDim`.

After v0.9.0, all four ChebyshevSharp classes support integration — matching PyChebyshev v0.17.0 parity. Roots / Min / Max on Slider and TT remain deferred (Python defers to v0.21).

### PyChebyshev parity tracking

- `<PyChebyshevParity>` tag drops 0.18.0 → 0.17.0. This looks like a regression but is not — the parity tag is a non-monotonic indicator of "the most recent feature batch we ported." Phase 4 (v0.8.0) filled in v0.15+v0.16 features behind the v0.18.0 binary format that was already shipped, so the tag stayed at 0.18.0. Phase 5 (this release) ports v0.17.0 calculus completion features; the tag drops to 0.17.0 to indicate which batch was just delivered. Phase 6 will advance to v0.20.1.
- The `<Version>` (release-engineering version) advances monotonically: 0.8.0 → 0.9.0.

### Test count: 902 → 946 (+44)

Phase 5 fan-out: 17 tests in `SliderIntegrateTests.cs` (full + partial + validation + ergonomics), 22 tests in `TtIntegrateTests.cs` (full + partial + validation + cross-class build-mode preservation), 5 helper tests appended to `CalculusTests.cs`.

See [PR #20](https://github.com/0xC000005/ChebyshevSharp/pull/20) for the full diff.

## [0.8.0] - 2026-04-28 — Ergonomics polish (PyChebyshev v0.15+v0.16 fill-in)

> **PyChebyshev parity stays at v0.18.0.** Phase 4 of the v0.20.1 phased port —
> backfills the v0.15+v0.16 ergonomics layer that was skipped during the initial
> port. Same pattern as Phase 3's binary `.pcb` format fill-in.

### Added — descriptor, additional data, registry, introspection

- `SetDescriptor(string)` / `GetDescriptor()` on all four classes — free-form
  text labels that survive Save/Load.
- `additionalData` constructor kwarg (`object?`) on all four classes. Threads
  user-supplied context through every `f(point, data)` call during
  `ChebyshevApproximation`/`ChebyshevSpline`/`ChebyshevSlider` build. Stored
  for introspection on `ChebyshevTT` (its function signature has no data arg).
- `GetDerivativeId(int[] orders)` registry on all four classes — returns a
  stable session-local int per registered orders tuple. New
  `Eval(double[] point, int derivativeId)` overload looks up the orders.
- `IsConstructionFinished()`, `GetConstructorType()`, `GetUsedNs()` on all
  four classes — runtime introspection of build state.

### Added — clone, accessors

- Typed `Clone()` per class (`ChebyshevApproximation Clone()`,
  `ChebyshevSpline Clone()`, etc.). Returns deep copy with `Function = null`
  (matches Save/Load convention).
- `GetMaxDerivativeOrder()` on all four classes.
- `GetErrorThreshold()`, `GetSpecialPoints()` on Approximation + Spline.
- `GetEvaluationPoints()`, `GetNumEvaluationPoints()` on all four classes.

### Added — deferred construction, typed records

- `deferBuild` constructor kwarg (`bool`) + `SetOriginalFunctionValues(double[] values)`
  instance mutator on Approximation + Spline. Construct shell now, populate
  values later. Bit-identical to the `FromValues()` factory.
- `ChebyshevTT` constructor: new `maxDerivativeOrder = 2` keyword-only kwarg.
- New public records `Domain`, `Ns`, `SpecialPoints` with implicit conversions
  to/from raw arrays. Optional ergonomic wrappers.

### JSON migration

- `Load()` for all four classes tolerates missing v0.8.0 fields in pre-v0.8.0
  JSON files. Defaults: `Descriptor = null`, `MaxDerivativeOrder = 2`,
  `SpecialPoints = null`, empty derivative-id registry.
- 4 committed fixture files in `tests/fixtures/json-pre-v080/` prove the
  migration path.
- `additionalData` is **not** serialized.
- Derivative-id registry now persists through Save/Load on all four classes.

### Test count: 812 → 884 (+72)

Phase 4 fan-out across 8 new test files plus appended cross-class tests. See
[PR #19](https://github.com/0xC000005/ChebyshevSharp/pull/19) for the full diff.

Phase 5 (integrate everywhere — Slider/TT integration on calculus,
PyChebyshev parity bump to v0.17.0) is next.

## [0.7.0] - 2026-04-28

### PyChebyshev parity: v0.18.0 (binary format fill-in)

Phase 3 of the v0.20.1 phased port. Adds a portable little-endian binary
serialization format (`.pcb`) so cross-language consumers (C, Rust, Julia) can
read ChebyshevSharp interpolants without the .NET runtime. Bit-for-bit
byte-compatible with PyChebyshev v0.14's format.

#### Added

- `ChebyshevApproximation.Save(string path, string format = "json")` and
  `ChebyshevSpline.Save(string path, string format = "json")` — `format` accepts
  `"json"` (existing default) or `"binary"` (the portable `.pcb` format).
- `ChebyshevApproximation.Load(string path)` and `ChebyshevSpline.Load(string path)`
  now auto-detect JSON vs binary by sniffing the first 4 bytes for the
  `b"PCB\x00"` magic header.
- `static int ChebyshevApproximation.PeekFormatVersion(string path)` and
  `static int ChebyshevSpline.PeekFormatVersion(string path)` — read the major
  version byte without parsing the body.
- New `Internal/PcbFormat.cs` holding all binary read/write logic with explicit
  little-endian assertions.

#### Changed

- `ChebyshevSpline.Save(path, format="binary")` throws `NotSupportedException`
  for splines built with nested per-piece `nNodes` (the `int[][]` form from
  Phase 1's special-points work). Use `format="json"` for those.
- `ChebyshevSlider` and `ChebyshevTT` remain JSON-only in v0.7.0.

#### Test count: 794 → 797 (+3 fixture-based tests)

See `docs/docs/binary-format.md` for the full format documentation and the
cross-language round-trip guide.

## [0.6.0] - 2026-04-28

### PyChebyshev parity: v0.18.0

#### Added — TT canonicalization + ALS

- `ChebyshevTT.OrthLeft(int position)` and `OrthRight(int position)` —
  in-place QR/LQ canonicalization of the TT chain.
- `ChebyshevTT.InnerProduct(ChebyshevTT)` — Frobenius inner product of
  two TTs' Chebyshev coefficient tensors.
- `Build(method: "als")` — rank-adaptive alternating least-squares build
  mode. Starts at rank 1 and grows by 1 per outer iteration until the
  grid residual falls below `tolerance` or rank reaches `maxRank`.
- `ChebyshevTT.RunCompletion(double tolerance, int maxIter)` — refine an
  already-built TT in place via fixed-rank ALS sweeps.
- New `Method` property mirroring Python's `tt.method` attribute.
- New `BuildWarning` property — set when ALS hits `maxRank` before
  tolerance is satisfied (replaces Python's `RuntimeWarning`).

#### Added — TT factories, materialization, slicing, algebra

- `ChebyshevTT.Nodes(numDim, domain, nNodes)` — static factory matching
  `ChebyshevApproximation.Nodes`.
- `ChebyshevTT.FromValues(tensorValues, ...)` — TT-SVD compress a
  precomputed dense tensor into a TT (skips TT-Cross).
- `ChebyshevTT.ToDense()` — materialize the TT chain into a flat row-major
  dense tensor. Throws `OverflowException` on huge shapes.
- `ChebyshevTT.Slice(int dim, double value)` — fix a dimension at a value,
  returning a lower-dim TT.
- `ChebyshevTT.Extrude(int dim, (double, double), int)` — insert a new
  dimension where the function is constant.
- Operators `+`, `-`, scalar `*` and `/`, unary `-`. Binary operators
  round to `max(maxRank_a, maxRank_b)` at default tolerance `1e-12`.
- In-place methods `AddInPlace`, `SubInPlace`, `ScalarMulInPlace`,
  `ScalarDivInPlace`, `NegateInPlace`, `RoundInPlace(tolerance)`.

#### Changed

- TT JSON serialization format bumped to `"0.6.0"` to persist `Method`.
  Loading 0.5.0 files is supported (Method backfills to null).
- `Internal/TensorTrainKernel.cs` split into kernel + algebra + extrude
  modules. Public API and behavior unchanged.

#### Skipped

- Multi-dim variadic forms of `Extrude`/`Slice` (Python accepts a list
  of tuples). C# surface is single-dim per call; chain calls for
  multi-dim. No information lost; cleaner overload set.

## [0.5.0] - 2026-04-27

### PyChebyshev parity: v0.12.0

#### Added — Error-Driven Construction

- `ChebyshevApproximation` and `ChebyshevSpline` constructors accept
  `errorThreshold` and `maxN` parameters. `nNodes` may be `int?[]` with
  `null` per dim signalling auto-N for that dimension.
- New `static int ChebyshevApproximation.GetOptimalN1(...)` 1-D capacity
  estimator.
- New `double? GetErrorThreshold()` accessor on Approximation and Spline.
- New `string? BuildWarning` property — set when `maxN` is reached before
  `errorThreshold` is satisfied (replaces Python's `RuntimeWarning`).
- New internal `Internal/AdaptiveBuild.cs` runs the doubling loop.
- New `double[] ErrorEstimatePerDim()` public method (was internal in
  Python; exposed here for symmetry with the new auto-N infrastructure).

#### Added — Special Points

- `ChebyshevSpline.WithSpecialPoints(...)` static factory: kink
  declaration with `specialPoints` (mirrors Python's `special_points` kwarg
  via a C#-idiomatic factory, since constructors cannot return a different
  type).
- `ChebyshevSpline` accepts a nested `int[][]` form for `nNodes`,
  per-sub-interval. `nNodesNested[d][i]` is the node count for piece `i`
  along dimension `d`.

#### Changed

- `Build()` is now a public dispatcher; the original behavior moved to a
  private `BuildFixedGrid()`. No behavior change for fixed-N callers.
- `ErrorEstimate()` is now backed by `ErrorEstimatePerDim().Sum()`. Cache
  semantics unchanged.
- JSON `Save`/`Load` format version bumped to "0.5.0". `Load` backfills
  `OriginalNNodes`, `ErrorThreshold`, `MaxN` for older files (default
  values: `OriginalNNodes` ← `NNodes`, `ErrorThreshold` ← null, `MaxN`
  ← 64).

#### Skipped

- Python's `ChebyshevApproximation(special_points=...)` constructor
  dispatch to `ChebyshevSpline` is not mirrored. C# constructors cannot
  return a different type. Use `ChebyshevSpline.WithSpecialPoints(...)`.

## [0.4.0] - 2026-02-27

### Added

- `ChebyshevTT` -- Phase 4 Tensor Train Chebyshev interpolation for high-dimensional functions (5+ dimensions)
- TT-Cross decomposition with maxvol pivoting, adaptive rank selection, and evaluation caching
- TT-SVD decomposition for deterministic Frobenius-controlled approximation on small grids
- TT API: `Eval`, `EvalBatch` (vectorized), `EvalMulti` (finite-difference derivatives), `ErrorEstimate`, `Save`/`Load`
- Finite-difference derivatives: central differences for order 1 and 2, mixed partials via 4-point stencil, boundary nudging
- TT-specific properties: `TtRanks`, `CompressionRatio`, `TotalBuildEvals`
- Cross-language validation tests: 9 tests comparing C# TT-SVD output against hardcoded Python reference values
- Correctness tests: 16 additional tests covering mathematical invariants, edge cases, and robustness
- TT tests ported from PyChebyshev `test_tensor_train.py` (35 tests)
- Tensor Train Interpolation documentation page with theory, examples, and parameter guidance
- ChebyshevTT references added to all existing documentation pages

### Summary

All four phases complete. Feature parity with PyChebyshev v0.10.1 achieved. 613 tests passing.

## [0.3.0] - 2026-02-26

### Added

- `ChebyshevSlider` — Phase 3 sliding technique for high-dimensional approximation via additive decomposition around a pivot point
- Slider API: eval, eval_multi, error_estimate, save/load, extrude, slice, arithmetic operators (+, -, *, /, unary -)
- Slider tests ported from PyChebyshev `test_slider.py` (40 tests) plus cross-type algebra (19 tests) and extrude/slice (10 tests)
- C#-specific slider tests: validation, serialization, eval, properties, error estimation, arithmetic edge cases, extrude/slice edge cases (53 tests)
- Sliding Technique documentation page with algorithm, LaTeX math, examples, and cross-references
- ChebyshevSlider references added to all existing documentation pages (introduction, getting-started, advanced-usage, calculus, serialization, performance)
- ChebyshevSlider API reference auto-generated via DocFX

## [0.2.0] - 2026-02-26

### Added

- `ChebyshevSpline` — Phase 2 piecewise Chebyshev interpolation with user-specified knots at singularities
- Full spline API: eval, eval_multi, eval_batch, error_estimate, save/load, nodes, from_values, extrude, slice, integrate, roots, minimize, maximize, arithmetic operators
- Spline tests ported from PyChebyshev `test_spline.py` (55 tests)
- C#-specific spline tests: validation, serialization, knot routing, immutability, concurrent eval (73 tests)
- BLAS-backed GEMV/GEMM via `BlasSharp.OpenBlas` NuGet package for tensor contraction
- Pre-transposed differentiation matrices (computed once, stored as flat arrays)
- FFT-based DCT-II (O(n log n)) for n > 32
- Piecewise Chebyshev documentation page with Gibbs phenomenon, Bernstein ellipse math, and examples
- 5 additional Phase 1 tests (207 → 212): `Test_verbose_build`, `Test_load_wrong_type_raises`, `Test_integrate_cross_validate_scipy`, `Test_scipy_cross_validation`, `Test_bounds_length_mismatch_raises`

### Changed

- 2–4x speedup for 1D–3D eval, 1.5–2.5x for 5D via BLAS and pre-transposed matrices
- Shape allocation elimination in `VectorizedEval`
- Simplified `PrecomputeTransposedDiffMatrices` to single-pass transpose+flatten

### Removed

- `NativeBlas` wrapper class (use `BlasSharp` directly)
- Dead code: old shape-based `MatmulLastAxis`/`MatmulLastAxisMatrix` overloads
- Unnecessary `DiffMatricesT` intermediate (transpose directly to flat arrays)

### Dependencies

- Added `BlasSharp.OpenBlas` 0.3.0 for cross-platform OpenBLAS

## [0.1.0] - 2026-02-24

### Added

- Project scaffold: solution, library (net8.0;net10.0), xUnit test project
- PyChebyshev reference submodule at `ref/PyChebyshev/`
- CI/CD: GitHub Actions for testing (.NET 8 + 10), NuGet publishing, Dependabot auto-merge
- Branch protection ruleset on main
- Codecov integration
- `ChebyshevApproximation` — Phase 1 implementation with 207 passing tests
- DocFX documentation site with GitHub Pages deployment

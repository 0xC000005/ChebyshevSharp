# Performance

ChebyshevSharp evaluates models with managed, vectorized arithmetic. It needs no native libraries.

## How evaluation works

`Eval` contracts an N-dimensional tensor one axis at a time until one number is left.

- **Vectorized arithmetic.** Each contraction adds scaled rows of the tensor with [System.Numerics.Tensors](https://www.nuget.org/packages/System.Numerics.Tensors), starting with the first axis. Rows are processed in blocks that fit in the processor cache.
- **Cheap derivatives.** A derivative changes the interpolation weights for its axis, not the whole tensor. A derivative therefore costs about the same as a value.
- **Reused buffers.** Intermediate tensors come from a shared pool. Large temporary arrays would trigger garbage collections that pause every thread.

Models can be evaluated from several threads at once.

### Evaluation times

Times for one evaluation on a Core i7-12700K with .NET 10 on Linux. "Before" is the earlier OpenBLAS code.

| Grid | Value: before → now | First derivative | Second derivative |
|---|---:|---:|---:|
| 20 | 0.11 → 0.03 µs | 0.23 → 0.13 µs | 0.34 → 0.22 µs |
| 20 × 20 | 0.26 → 0.25 µs | 0.80 → 0.35 µs | 1.3 → 0.46 µs |
| 15 × 12 × 10 | 0.59 → 0.43 µs | 2.2 → 0.49 µs | 3.8 → 0.54 µs |
| 50 × 50 × 50 | 12.0 → 10.6 µs | 191 → 13.4 µs | 368 → 13.8 µs |
| 11 per axis, 5-D | 42.7 → 20.0 µs | 212 → 19.9 µs | 384 → 20.0 µs |
| 30 per axis, 4-D | 94.5 → 100 µs | 1,802 → 99.9 µs | 2,959 → 100 µs |

Derivatives are on the last axis, where the old method was slowest.

Values on some very large grids are slower than before. A 1,000 × 1,000 grid went from 62 µs to about 115 µs.

### FFT-based DCT-II

Chebyshev coefficient extraction for `ErrorEstimate()` uses an O(n log n) DCT-II via FFT (MathNet.Numerics Fourier transform) for polynomial orders above 32. For small orders (n <= 32), a direct O(n^2) summation avoids the FFT setup overhead.

## ChebyshevSpline Performance

`ChebyshevSpline` evaluation adds a thin routing layer on top of `ChebyshevApproximation`. The overhead consists of one `Array.BinarySearch` per dimension (O(log k) where k is the number of knots) followed by a standard `Eval` on the selected piece.

Since each piece has fewer nodes than a global interpolant of equivalent accuracy, each evaluation does less work. The trade-off is more function evaluations at build time (one full tensor grid per piece) and slightly higher per-eval overhead from piece routing.

**When to expect similar performance:** For functions with singularities, the spline achieves target accuracy with far fewer nodes per piece than a global interpolant would need. The reduced per-piece tensor size often more than compensates for the routing overhead.

**When to expect overhead:** For smooth functions where a global interpolant already works well, the spline adds routing cost with no accuracy benefit. Use `ChebyshevApproximation` in this case.

Spline benchmarks are available in the `SplineBenchmarks` class in the benchmark project. Run them with:

```bash
dotnet run -c Release --project benchmarks/ChebyshevSharp.Benchmarks -- --filter '*Spline*'
```

## ChebyshevSlider Performance

`ChebyshevSlider` trades approximation fidelity for dramatically reduced build cost in high dimensions. Instead of a single tensor grid with $\prod_i n_i$ evaluations, it builds one small `ChebyshevApproximation` per partition group. The slide-grid build cost is $\sum_g \prod_{i \in g} n_i$; the actual source-function call count also includes one pivot evaluation.

For example, a 6D function with 10 nodes per dimension and partition `[[0,1],[2,3],[4,5]]`:
- Full tensor grid: $10^6 = 1{,}000{,}000$ evaluations
- Slider (three 2D groups): $3 \times 10^2 = 300$ slide-grid evaluations, plus one pivot evaluation

Evaluation involves summing the contributions of each slide (one `Eval` per group) plus the pivot value. For k groups, each eval is approximately k times the cost of evaluating a single low-dimensional `ChebyshevApproximation`. The additive overhead is usually small compared with the build cost savings, but benchmark it if the partition has many groups or the model is used in a latency-sensitive path.

**When to expect good accuracy:** Functions that are additively separable or nearly so — where cross-group interactions are weak relative to within-group effects. The error estimate (`ErrorEstimate()`) reports the sum of per-slide interpolation diagnostics.

**When to expect reduced accuracy:** Functions with strong interactions between dimensions in different partition groups. The sliding technique cannot capture cross-group coupling beyond the pivot point, and its error estimate does not bound that decomposition error. Consider using `ChebyshevApproximation` (for moderate dimensions) or [`ChebyshevTT`](tensor-train.md) (for high dimensions with coupling).

## ChebyshevTT Performance

`ChebyshevTT` uses TT-Cross to target about $O(d \cdot n \cdot r^2)$ function evaluations for bounded-rank tensors instead of the full $n^d$ grid. Evaluation contracts Chebyshev polynomial basis vectors against the TT coefficient cores with cost proportional to $\sum_k r_{k-1} n_k r_k$ per point.

**Build cost comparison** (5D, 11 nodes per dim, bounded rank):
- Full tensor (`ChebyshevApproximation`): 161,051 evaluations
- TT-Cross: targets far fewer evaluations when the sampled tensor has low TT rank

The exact TT-Cross count depends on the function, seed, rank cap, sweep limit,
internal random grid checks, and evaluation-cache reuse. Inspect
`TotalBuildEvals`, `TtRanks`, and held-out error for the model you built.

**Eval cost:** For moderate ranks, TT evaluation is usually dominated by small
rank-space contractions rather than dense tensor contractions. Benchmark latency on the
target hardware when TT evaluation sits in a Monte Carlo or calibration loop.

**Several derivatives:** pass all the orders to one `EvalBatch` or `EvalMulti` call. They share most of
the work. See [Batch evaluation](tensor-train.md#batch-evaluation) for timings. For one order,
`EvalBatch` takes about as long as calling `Eval` in a loop.

**When to use TT vs. Slider:** If the function is nearly additively separable, `ChebyshevSlider` provides simpler error analysis. If cross-variable coupling is significant (e.g., $S \cdot \sigma$ interactions in Black-Scholes), `ChebyshevTT` captures it through higher TT rank.

## References

1. Berrut, J.-P. & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation." *SIAM Review* 46(3):501-517.
2. Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.* SIAM.
3. Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on Scientific Computing* 33(5):2295--2317.

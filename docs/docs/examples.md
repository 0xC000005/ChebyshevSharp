---
title: Examples
---

# Examples

The repository includes runnable console projects. They are intended to be
small enough to read in one sitting and concrete enough to verify that the local
toolchain, package reference, and public API are working.

Run the examples from the repository root:

```bash
dotnet run --project examples/QuickStart/QuickStart.csproj
dotnet run --project examples/SliderPartitionValidation/SliderPartitionValidation.csproj
dotnet run --project examples/TensorTrainHighDim/TensorTrainHighDim.csproj
dotnet run --project examples/FixedRateBondSurrogate/FixedRateBondSurrogate.csproj
dotnet run --project examples/CallableBondSurrogate/CallableBondSurrogate.csproj
dotnet run --project examples/ContinuousStateDynamicProgramming/ContinuousStateDynamicProgramming.csproj
dotnet run --project examples/AmericanOptionDynamicChebyshev/AmericanOptionDynamicChebyshev.csproj
```

## QuickStart

`examples/QuickStart` prices a knock-out call that is checked against its barrier every day:

1. Build a `ChebyshevApproximation` in spot, volatility and rate from 495 direct prices.
2. Evaluate the price, Delta and Gamma, next to the direct price and its finite differences.
3. Measure the largest price error at 100 random points.
4. Time one price, direct and from the model.

Use this example before adapting the larger snippets in
[Getting Started](getting-started.md).

## SliderPartitionValidation

`examples/SliderPartitionValidation` demonstrates the high-dimensional Slider
workflow:

1. Define an 8D model with known pairwise interactions.
2. Build one `ChebyshevSlider` with the correct pair grouping.
3. Build a second slider with an intentionally weak singleton grouping.
4. Compare build costs against the dense grid size.
5. Validate both sliders on held-out points and compare a derivative.

Use this example when deciding whether a proposed partition is a modelling
assumption you can defend. A small `ErrorEstimate()` does not prove the partition
captures cross-group interactions; held-out points far from the pivot are the
more important check.

## TensorTrainHighDim

`examples/TensorTrainHighDim` demonstrates the high-dimensional TT-Cross
workflow:

1. Define a smooth 7D coupled model.
2. Build a `ChebyshevTT` with `method: "cross"`.
3. Compare the dense grid size with the number of TT-Cross evaluations.
4. Inspect TT ranks and compression ratio.
5. Check one held-out point against the original function.

Use this example when the dense grid size `prod(n_i)` is the limiting factor and
the model is expected to have moderate numerical TT ranks. If the TT ranks grow
to the rank cap or the held-out error is too high, increase the rank cap, adjust
the node counts, or use a dense/spline/slider representation instead.

## FixedRateBondSurrogate

Prices a fixed-rate bond with QLNet. With `--compare`, it checks the exact cashflow formula and
three Chebyshev fits against QLNet. The formula is exact and faster than every fit, so this bond
needs no surrogate. See the [case study](fixed-rate-bond-surrogate.md).

```bash
dotnet run -c Release --project examples/FixedRateBondSurrogate/FixedRateBondSurrogate.csproj -- --compare
```

The curve data is stored in the repository, so the example downloads nothing. To regenerate it,
use the script in `tools/RefreshFixedRateBondMarketData/`.

## CallableBondSurrogate

`examples/CallableBondSurrogate` prices a bond that the issuer can repay early, and its
sensitivity to 60 points on the yield curve. By default it prints one QLNet price. The
`--compare` mode, which takes one to two minutes, compares a fast copy of QLNet's tree, two tensor
train fits and Dynamic Chebyshev:

```bash
dotnet run -c Release --project examples/CallableBondSurrogate/CallableBondSurrogate.csproj -- --compare
```

See the [Callable Bond Case Study](callable-bond-surrogate.md).

## AmericanOptionDynamicChebyshev

`examples/AmericanOptionDynamicChebyshev` demonstrates an optimal-stopping
workflow for a one-factor American put. It uses QLNet as the finite-difference
reference, then compares Longstaff-Schwartz regression, a Stanford-style LSPI
reinforcement-learning baseline, and a Dynamic Chebyshev continuation-value
solver:

```bash
dotnet run --project examples/AmericanOptionDynamicChebyshev/AmericanOptionDynamicChebyshev.csproj
```

Its main lesson is to keep the exercise decision exact, interpolate the smoother
value of waiting, and split each integral at the exercise boundary. Every method
prices the same exercise dates. The output reports price, Delta, Gamma, build
cost and query time.

For the full narrative, see the
[American Option Dynamic Chebyshev Case Study](american-option-dynamic-chebyshev.md).
For the reusable implementation pattern, see
[Continuous-State Dynamic Programming](continuous-state-dynamic-programming.md).

## ContinuousStateDynamicProgramming

`examples/ContinuousStateDynamicProgramming` demonstrates the generic
finite-horizon Bellman-collocation API in `ChebyshevSharp.DynamicProgramming`.
It runs two non-option examples:

1. dynamic asset allocation, with wealth as the continuous state and risky
   weight as a discrete action grid;
2. stochastic growth, with capital as the continuous state and savings rate as
   a discrete action grid.

```bash
dotnet run --project examples/ContinuousStateDynamicProgramming/ContinuousStateDynamicProgramming.csproj
```

Use this example when learning the generic dynamic-programming layer before
adapting the finance-specific American option case study.

## When to run them

Run the examples when changing public workflows, constructor defaults,
serialization behavior, domain validation, or documentation snippets that show
first-use code. CI runs five of them. It does not run
`CallableBondSurrogate` or `AmericanOptionDynamicChebyshev`, but the test suite covers both.

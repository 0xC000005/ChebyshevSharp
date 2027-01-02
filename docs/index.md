---
_layout: landing
title: Fast copies of slow pricing functions
description: ChebyshevSharp is a .NET library that replaces a slow, smooth function of several inputs with a polynomial, and gives you its values and Greeks in about a microsecond.
---

# ChebyshevSharp

**Replace a slow pricing function with a fast copy, and get its Greeks too.**

ChebyshevSharp calls your function at a few hundred chosen points and fits a polynomial through them.
After that, values, derivatives, integrals and roots come from the polynomial, and your function is
not called again. It needs .NET 10 or later and no native libraries.

```bash
dotnet add package ChebyshevSharp
```

<p>
  <a class="btn btn-primary" href="docs/getting-started.md">Build your first one</a>
  <a class="btn btn-default" href="docs/which-class.md">Choose a class</a>
  <a class="btn btn-default" href="api/ChebyshevSharp.yml">API</a>
</p>

## What You Gain

Take a one-year knock-out call that is checked against its barrier every day. It has no closed-form
price. The direct method in the example steps back through 252 days.

| | Direct | ChebyshevSharp |
|---|---:|---:|
| One price | 8 ms | 0.0003 ms |
| Cost up front | none | 495 prices, about 4 s |
| Largest price error | | 0.00002 |
| Largest Delta error | | 0.0002 |
| Largest Gamma error | | 0.0005 |

[!code-csharp[](../examples/QuickStart/Program.cs#build)]

The second argument of `Eval` says how many times to differentiate in each input. `KnockOutCall` is
your pricer: it takes a `double[]` and returns a `double`. The full program is in
[examples/QuickStart](https://github.com/0xC000005/ChebyshevSharp/blob/main/examples/QuickStart/Program.cs).
It also checks the price at 100 random points.

The errors in the table come from a larger check. They are the largest over 200 random points and a grid that includes the edges of the domain,
against the direct price and its finite differences. Delta and Gamma are worst at the edges, so build
on a slightly wider domain than you will query. The times are from one thread of an Intel Core i7-12700K,
after .NET has warmed up.

## Is It Right for Your Problem?

It pays off when **all three** are true:

- **The function is slow,** even when it is written well. If a formula gives the answer, use the formula.
  The [fixed-rate bond study](docs/fixed-rate-bond-surrogate.md) shows one beating every fit.
- **You need more values than the build costs.** The example breaks even after about 500 prices.
- **The function is smooth,** or you know where its kinks are. Monte Carlo prices are noisy, so use the
  same random numbers at every grid point.

## Choose a Class

| Your function | Use |
|---|---|
| Smooth, and the full grid is affordable (7 inputs with 11 nodes each is already 19 million values) | [`ChebyshevApproximation`](docs/getting-started.md) |
| Has a kink or jump at a known place, such as a strike | [`ChebyshevSpline`](docs/spline.md) |
| Many inputs, in groups that barely affect each other | [`ChebyshevSlider`](docs/slider.md) |
| Many inputs that do affect each other | [`ChebyshevTT`](docs/tensor-train.md) |
| A decision at each date, such as early exercise | [`FiniteHorizonBellmanSolver`](docs/continuous-state-dynamic-programming.md) |

## See It on Real Products

- **[American put with fixed exercise dates](docs/american-option-dynamic-chebyshev.md).** Price, Delta and
  Gamma in 14 µs per spot, after a build of 0.35 s.
- **[Callable bond](docs/callable-bond-surrogate.md).** An 80-step pricing tree is off by up to 15% in curve
  risk. The Chebyshev model shows it.
- **[Fixed-rate bond](docs/fixed-rate-bond-surrogate.md).** When *not* to use this library.

Coming from version 0.15? The [upgrade notes](docs/changelog.md#upgrading) say what to change.

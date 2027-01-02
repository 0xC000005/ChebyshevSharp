# ChebyshevSharp

[![Tests](https://github.com/0xC000005/ChebyshevSharp/actions/workflows/test.yml/badge.svg)](https://github.com/0xC000005/ChebyshevSharp/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/0xC000005/ChebyshevSharp/graph/badge.svg)](https://codecov.io/gh/0xC000005/ChebyshevSharp)
[![NuGet](https://img.shields.io/nuget/v/ChebyshevSharp.svg)](https://www.nuget.org/packages/ChebyshevSharp)
[![NuGet Downloads](https://img.shields.io/nuget/dt/ChebyshevSharp.svg)](https://www.nuget.org/packages/ChebyshevSharp)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![.NET 10](https://img.shields.io/badge/.NET-10.0-blue.svg)](https://dotnet.microsoft.com/)

**Replace a slow pricing function with a fast copy, and get its Greeks too.**

ChebyshevSharp calls your function at a few hundred chosen points and fits a polynomial through them.
After that, values, derivatives, integrals and roots come from the polynomial, and your function is
not called again. It needs .NET 10 or later and no native libraries.

```bash
dotnet add package ChebyshevSharp
```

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

```csharp
using ChebyshevSharp;

var model = new ChebyshevApproximation(
    function: KnockOutCall,
    domain: [[90, 120], [0.15, 0.40], [0.00, 0.05]], // spot, volatility, rate
    nNodes: [11, 9, 5]);
model.Build(); // calls KnockOutCall 495 times

double[] market = [100, 0.25, 0.03];
double price = model.Eval(market);            // 10.3053
double delta = model.Eval(market, [1, 0, 0]); //  0.6889
double gamma = model.Eval(market, [2, 0, 0]); //  0.0077
```

The second argument of `Eval` says how many times to differentiate in each input. `KnockOutCall` is
your pricer: it takes a `double[]` and returns a `double`. The full program is in
[examples/QuickStart](https://github.com/0xC000005/ChebyshevSharp/blob/main/examples/QuickStart/Program.cs).

The errors are the largest over 200 random points and a grid that includes the edges of the domain,
against the direct price and its finite differences. Delta and Gamma are worst at the edges, so build
on a slightly wider domain than you will query. The times are from one thread of an Intel Core i7-12700K,
after .NET has warmed up.

## Is It Right for Your Problem?

It pays off when **all three** are true:

- **The function is slow,** even when it is written well. If a formula gives the answer, use the formula.
  The [fixed-rate bond study](https://0xc000005.github.io/ChebyshevSharp/docs/fixed-rate-bond-surrogate.html) shows one beating every fit.
- **You need more values than the build costs.** The example breaks even after about 500 prices.
- **The function is smooth,** or you know where its kinks are. Monte Carlo prices are noisy, so use the
  same random numbers at every grid point.

## Choose a Class

| Your function | Use |
|---|---|
| Smooth, and the full grid is affordable (7 inputs with 11 nodes each is already 19 million values) | [`ChebyshevApproximation`](https://0xc000005.github.io/ChebyshevSharp/docs/getting-started.html) |
| Has a kink or jump at a known place, such as a strike | [`ChebyshevSpline`](https://0xc000005.github.io/ChebyshevSharp/docs/spline.html) |
| Many inputs, in groups that barely affect each other | [`ChebyshevSlider`](https://0xc000005.github.io/ChebyshevSharp/docs/slider.html) |
| Many inputs that do affect each other | [`ChebyshevTT`](https://0xc000005.github.io/ChebyshevSharp/docs/tensor-train.html) |
| A decision at each date, such as early exercise | [`FiniteHorizonBellmanSolver`](https://0xc000005.github.io/ChebyshevSharp/docs/continuous-state-dynamic-programming.html) |

## See It on Real Products

- **[American put with fixed exercise dates](https://0xc000005.github.io/ChebyshevSharp/docs/american-option-dynamic-chebyshev.html).** Price, Delta and
  Gamma in 14 µs per spot, after a build of 0.35 s.
- **[Callable bond](https://0xc000005.github.io/ChebyshevSharp/docs/callable-bond-surrogate.html).** An 80-step pricing tree is off by up to 15% in curve
  risk. The Chebyshev model shows it.
- **[Fixed-rate bond](https://0xc000005.github.io/ChebyshevSharp/docs/fixed-rate-bond-surrogate.html).** When *not* to use this library.

## Documentation and Help

- [Documentation](https://0xc000005.github.io/ChebyshevSharp/), [API reference](https://0xc000005.github.io/ChebyshevSharp/api/ChebyshevSharp.html) and [changelog](https://0xc000005.github.io/ChebyshevSharp/docs/changelog.html)
- [Check the accuracy](https://0xc000005.github.io/ChebyshevSharp/docs/error-estimation.html) before you use the numbers
- Questions: [GitHub Discussions](https://github.com/0xC000005/ChebyshevSharp/discussions)
- Bugs and wrong numbers: [open an issue](https://github.com/0xC000005/ChebyshevSharp/issues/new/choose)
- Security: follow the [security policy](https://github.com/0xC000005/ChebyshevSharp/security/policy), not a public issue
- To change the code, read [CONTRIBUTING.md](https://github.com/0xC000005/ChebyshevSharp/blob/main/CONTRIBUTING.md) and the [code of conduct](https://github.com/0xC000005/ChebyshevSharp/blob/main/CODE_OF_CONDUCT.md)

MIT license.

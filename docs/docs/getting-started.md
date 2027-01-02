# Getting Started

## Installation

Install ChebyshevSharp from NuGet:

```bash
dotnet add package ChebyshevSharp
```

ChebyshevSharp is fully managed. It needs no native libraries on Windows, Linux or macOS.

## Quick Start

### 1. Define a function

ChebyshevSharp interpolates functions that take a point, as a `double[]`, and return a `double`:

```csharp
using ChebyshevSharp;

// A 2D function: f(x, y) = sin(x) * cos(y)
double MyFunction(double[] x)
{
    return Math.Sin(x[0]) * Math.Cos(x[1]);
}
```

If your function needs other data, such as market parameters, capture it in a lambda.

### 2. Build the interpolant

Specify the domain bounds and the node count of each dimension:

```csharp
var cheb = new ChebyshevApproximation(
    function: MyFunction,
    domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
    nNodes: new[] { 11, 11 }
);
cheb.Build();
```

`Build()` evaluates the function at all 11 x 11 = 121 Chebyshev node combinations and pre-computes the barycentric weights and differentiation matrices. This is a one-time cost.

**Choosing node counts:** 10-15 nodes per dimension is typical for smooth functions. The interpolation error decreases exponentially with node count (spectral convergence), so adding a few nodes can gain several digits of accuracy. Step 4 shows how to check the result.

### 3. Evaluate

```csharp
// Function value
double value = cheb.Eval(new[] { 0.5, 0.3 });

// Partial derivative df/dx0
double dfdx0 = cheb.Eval(new[] { 0.5, 0.3 }, new[] { 1, 0 });

// Second derivative d²f/dx1²
double d2fdx1 = cheb.Eval(new[] { 0.5, 0.3 }, new[] { 0, 2 });
```

Without a second argument, `Eval` returns the function value. The second argument gives the derivative order along each dimension: `{1, 0}` means first derivative with respect to dimension 0, `{0, 2}` means second derivative with respect to dimension 1.

Evaluation points must be inside the declared domain. For the example above, both coordinates must be between `-1.0` and `1.0`; out-of-domain points throw `ArgumentOutOfRangeException` rather than extrapolating silently.

Derivatives are exact derivatives of the fitted polynomial, not finite differences. Their errors are usually larger than the error in the value, most of all near the edges of the domain.

### 4. Check accuracy

Compare the model with the function between the grid points and at a corner:

```csharp
foreach (double[] p in new[] { new[] { 0.5, 0.3 }, new[] { 1.0, 1.0 } })
{
    double valueError = Math.Abs(cheb.Eval(p) - MyFunction(p));
    double slopeError = Math.Abs(cheb.Eval(p, new[] { 1, 0 }) - Math.Cos(p[0]) * Math.Cos(p[1]));
    Console.WriteLine($"value {valueError:E1}, slope {slopeError:E1}");
}
// value 1.1E-011, slope 2.5E-010
// value 1.1E-011, slope 1.6E-009
```

If the errors are too large, increase the node counts. When you have no values to compare with, use the built-in estimate:

```csharp
Console.WriteLine($"{cheb.ErrorEstimate():E1}");  // 1.1E-008
```

`ErrorEstimate()` looks at the size of the last two Chebyshev coefficients in each dimension. It is a diagnostic, not a bound. See [Error Estimation](error-estimation.md).

### 5. Save for later

```csharp
cheb.Save("my_interpolant.json");

// Later, in another process:
var restored = ChebyshevApproximation.Load("my_interpolant.json");
double val = restored.Eval(new[] { 0.5, 0.3 });
```

See [Serialization & Construction](serialization.md) for the file formats.

The same workflow is available as a runnable console project:

```bash
dotnet run --project examples/QuickStart/QuickStart.csproj
```

See [Examples](examples.md) for the high-dimensional Tensor Train example and
guidance on when to run the example projects.

## Choosing the Right Class

Start with `ChebyshevApproximation` when the function is smooth and the full grid is affordable.
See [Which Class Should I Use?](which-class.md) for the other cases.

## Next Steps

- [Which Class Should I Use?](which-class.md) — decision guide for dense, spline, sliding, and TT approximations
- [Mathematical Concepts](concepts.md) — theory behind Chebyshev interpolation, Bernstein ellipse, spectral convergence
- [Error-Driven Construction](error-driven-construction.md) — select node counts based on measured error
- [Piecewise Chebyshev Interpolation](spline.md) — handling discontinuities with ChebyshevSpline
- [Sliding Technique](slider.md) — high-dimensional approximation with ChebyshevSlider
- [Tensor Train Interpolation](tensor-train.md) — high-dimensional approximation with general coupling via ChebyshevTT
- [Computing Greeks](greeks.md) — analytical derivatives for option Greeks
- [Calculus](calculus.md) — integration, root-finding, minimization, maximization
- [Evaluation Methods](advanced-usage.md) — evaluating many points or several derivatives
- [Error Estimation](error-estimation.md) — measuring interpolation accuracy via DCT-II
- [Serialization & Construction](serialization.md) — `Save` and `Load`
- [Pre-computed Values](from-values.md) — building from values computed elsewhere, with `Nodes` and `FromValues`
- [Performance](performance.md) — how evaluation works and how long it takes
- [Testing & Validation](testing-and-validation.md) — local quality gates, property tests, and mutation testing
- [Citations](citations.md) — references used by the algorithms and documentation
- [API Reference](../api/ChebyshevSharp.yml) — full class and method documentation

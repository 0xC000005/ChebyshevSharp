using ChebyshevSharp.Internal;
using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class CalculusValidationTests
{
    [Fact]
    public void Calculus_FixedDimNaN_RaisesArgumentException()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0] + x[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 7, 7 });
        cheb.Build();

        var fixedDims = new Dictionary<int, double> { { 1, double.NaN } };

        Assert.Throws<ArgumentException>(() => cheb.Roots(dim: 0, fixedDims: fixedDims));
        Assert.Throws<ArgumentException>(() => cheb.Minimize(dim: 0, fixedDims: fixedDims));
        Assert.Throws<ArgumentException>(() => cheb.Maximize(dim: 0, fixedDims: fixedDims));
    }

    [Fact]
    public void Calculus_FixedDimNaN_RaisesForSpline()
    {
        var spline = new ChebyshevSpline(
            x => Math.Abs(x[0]) + x[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 7, 7 },
            new[] { new[] { 0.0 }, Array.Empty<double>() });
        spline.Build();

        var fixedDims = new Dictionary<int, double> { { 1, double.NaN } };

        Assert.Throws<ArgumentException>(() => spline.Roots(dim: 0, fixedDims: fixedDims));
        Assert.Throws<ArgumentException>(() => spline.Minimize(dim: 0, fixedDims: fixedDims));
        Assert.Throws<ArgumentException>(() => spline.Maximize(dim: 0, fixedDims: fixedDims));
    }

    [Fact]
    public void Calculus_1D_WrongDim_Raises()
    {
        // 1D interpolant with dim=1 (should be 0)
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        cheb.Build();

        Assert.Throws<ArgumentException>(() => cheb.Roots(dim: 1));
    }

    [Fact]
    public void Calculus_1D_WithFixedDims_Raises()
    {
        // 1D interpolant with fixed dims (should be empty)
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        cheb.Build();

        Assert.Throws<ArgumentException>(() =>
            cheb.Roots(dim: 0, fixedDims: new Dictionary<int, double> { { 0, 0.5 } }));
    }

    [Fact]
    public void Calculus_MultiD_NoDim_Raises()
    {
        // 2D interpolant without specifying dim
        var cheb = new ChebyshevApproximation(
            x => x[0] + x[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10 });
        cheb.Build();

        Assert.Throws<ArgumentException>(() =>
            cheb.Roots(fixedDims: new Dictionary<int, double> { { 1, 0.0 } }));
    }

    [Fact]
    public void Calculus_MultiD_DimOutOfRange_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0] + x[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10 });
        cheb.Build();

        Assert.Throws<ArgumentException>(() =>
            cheb.Roots(dim: 5, fixedDims: new Dictionary<int, double> { { 0, 0.0 } }));
    }

    [Fact]
    public void CalculusRejectsAmbiguousOrNonfiniteCoordinates()
    {
        double[][] domain = [[0, 1], [0, 1]];
        Assert.Throws<ArgumentException>(() => Calculus.AllRanges([(0, 1)], domain));
        Assert.Throws<ArgumentException>(() => Calculus.ValidateCalculusArgs(2, 2, null, domain));
        Assert.Throws<ArgumentException>(() => Calculus.ValidateCalculusArgs(2, 0, new() { [1] = double.NaN }, domain));
        Assert.Throws<ArgumentException>(() => Calculus.ValidateCalculusArgs(1, 0, new() { [0] = 0 }, [[0, 1]]));
    }
}

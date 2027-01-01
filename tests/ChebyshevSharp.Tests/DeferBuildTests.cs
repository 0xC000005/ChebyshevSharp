// tests/ChebyshevSharp.Tests/DeferBuildTests.cs
using Xunit;

namespace ChebyshevSharp.Tests;

public class DeferBuildTests
{
    [Fact]
    public void Approx_DeferBuild_then_SetValues_matches_FromValues()
    {
        var values = new double[5 * 5];
        for (int i = 0; i < 25; i++) values[i] = i * 0.1;
        var fromValues = ChebyshevApproximation.FromValues(
            values,
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5 });

        var deferred = new ChebyshevApproximation(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5 },
            deferBuild: true);
        Assert.False(deferred.Built);
        deferred.SetOriginalFunctionValues(values);
        Assert.True(deferred.Built);

        double[] pt = { 0.3, 0.5 };
        Assert.Equal(fromValues.Eval(pt), deferred.Eval(pt), precision: 12);
        Assert.Equal("from_values", deferred.GetConstructorType());
    }

    [Fact]
    public void Approx_DeferBuild_Eval_before_SetValues_throws()
    {
        var deferred = new ChebyshevApproximation(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            deferBuild: true);
        Assert.Throws<InvalidOperationException>(() => deferred.Eval(new[] { 0.5 }));
    }

    [Fact]
    public void Approx_SetValues_null_throws_argument_null()
    {
        var deferred = new ChebyshevApproximation(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            deferBuild: true);

        Assert.Throws<ArgumentNullException>(() => deferred.SetOriginalFunctionValues(null!));
        Assert.False(deferred.Built);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Approx_SetValues_non_finite_throws_and_remains_deferred(double badValue)
    {
        var deferred = new ChebyshevApproximation(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            deferBuild: true);
        double[] values = [0.0, 1.0, badValue, 3.0, 4.0];

        Assert.Throws<ArgumentException>(() => deferred.SetOriginalFunctionValues(values));
        Assert.False(deferred.Built);
    }

    [Fact]
    public void Approx_SetValues_wrong_length_throws_and_remains_deferred()
    {
        var deferred = new ChebyshevApproximation(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            deferBuild: true);

        Assert.Throws<ArgumentException>(() => deferred.SetOriginalFunctionValues([0.0, 1.0]));
        Assert.False(deferred.Built);
    }

    [Fact]
    public void Approx_SetValues_after_construction_throws_invalid_operation()
    {
        var deferred = new ChebyshevApproximation(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            deferBuild: true);
        deferred.SetOriginalFunctionValues([0.0, 1.0, 2.0, 3.0, 4.0]);

        Assert.Throws<InvalidOperationException>(() =>
            deferred.SetOriginalFunctionValues([4.0, 3.0, 2.0, 1.0, 0.0]));
    }

    [Fact]
    public void Spline_DeferBuild_then_SetValues_works()
    {
        var values = new double[5];
        for (int i = 0; i < 5; i++) values[i] = i * 0.1;
        var deferred = new ChebyshevSpline(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            knots: new[] { System.Array.Empty<double>() });
        Assert.False(deferred.Built);
        deferred.SetOriginalFunctionValues(values);
        Assert.True(deferred.Built);
    }

    [Fact]
    public void Spline_DeferBuild_Save_before_SetValues_throws()
    {
        var deferred = new ChebyshevSpline(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            knots: new[] { System.Array.Empty<double>() });
        string tmp = System.IO.Path.GetTempFileName();
        try
        {
            Assert.Throws<InvalidOperationException>(() => deferred.Save(tmp));
        }
        finally
        {
            System.IO.File.Delete(tmp);
        }
    }

    [Fact]
    public void Spline_SetValues_null_throws_argument_null()
    {
        var deferred = new ChebyshevSpline(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            knots: new[] { System.Array.Empty<double>() });

        Assert.Throws<ArgumentNullException>(() => deferred.SetOriginalFunctionValues(null!));
        Assert.False(deferred.Built);
    }

    [Fact]
    public void Spline_SetValues_non_finite_failure_does_not_partially_construct_pieces()
    {
        var deferred = new ChebyshevSpline(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            knots: new[] { new[] { 0.0 } });
        double[] values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, double.NaN, 7.0, 8.0, 9.0];

        Assert.Throws<ArgumentException>(() => deferred.SetOriginalFunctionValues(values));
        Assert.False(deferred.Built);
    }

    [Fact]
    public void Spline_SetValues_wrong_length_throws_and_remains_deferred()
    {
        var deferred = new ChebyshevSpline(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            knots: new[] { new[] { 0.0 } });

        Assert.Throws<ArgumentException>(() => deferred.SetOriginalFunctionValues([0.0, 1.0]));
        Assert.False(deferred.Built);
    }

    [Fact]
    public void Spline_SetValues_after_construction_throws_invalid_operation()
    {
        var deferred = new ChebyshevSpline(
            _ => 0.0,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            knots: new[] { System.Array.Empty<double>() });
        deferred.SetOriginalFunctionValues([0.0, 1.0, 2.0, 3.0, 4.0]);

        Assert.Throws<InvalidOperationException>(() =>
            deferred.SetOriginalFunctionValues([4.0, 3.0, 2.0, 1.0, 0.0]));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DeferredGridCanBeQueriedThenPopulated(bool supplyValues)
    {
        var a = new ChebyshevApproximation(x => x[0], [[0, 1]], [5], deferBuild: true);
        double[] nodes = a.GetEvaluationPoints();
        Assert.Equal(5, nodes.Length);
        if (supplyValues) a.SetOriginalFunctionValues(nodes);
        else a.Build();
        Assert.Equal(0.3, a.Eval([0.3]), 12);
    }

    [Fact]
    public void AdaptiveGridNeedsResolvedCountsBeforeQuery()
    {
        var a = new ChebyshevApproximation(x => x[0], [[0, 1]], errorThreshold: 1e-6);
        Assert.Throws<InvalidOperationException>(() => a.GetEvaluationPoints());
        a.Build();
        Assert.Equal(a.GetNumEvaluationPoints(), a.GetEvaluationPoints().Length);
    }
}

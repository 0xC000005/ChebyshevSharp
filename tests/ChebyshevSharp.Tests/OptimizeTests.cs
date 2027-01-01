using ChebyshevSharp;
using System.Collections.Generic;
using System;
using Xunit;

namespace ChebyshevSharp.Tests;

public class OptimizeTests
{
    [Fact]
    public void Test_optimize_1d_with_small_order()
    {
        // Edge case: small n, minimize should still work.
        Func<double[], double> f = p => p[0] * p[0];
        var approx = new ChebyshevApproximation(f, new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        approx.Build();
        var (value, location) = approx.Minimize();
        Assert.Equal(0.0, value, precision: 4);
        Assert.Equal(0.0, location, precision: 4);
    }

    [Fact]
    public void Test_optimize_1d_constant_function()
    {
        // Edge case: constant function. min == max == any node.
        Func<double[], double> f = p => 7.0;
        var approx = new ChebyshevApproximation(f, new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        approx.Build();
        var (minVal, _) = approx.Minimize();
        var (maxVal, _) = approx.Maximize();
        Assert.Equal(7.0, minVal, precision: 8);
        Assert.Equal(7.0, maxVal, precision: 8);
    }
}

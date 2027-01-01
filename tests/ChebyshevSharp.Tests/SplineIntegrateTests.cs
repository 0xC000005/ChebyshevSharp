using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class SplineIntegrateTests
{
    [Fact]
    public void Integrate_Partial_WithBounds()
    {
        // Partial integration with custom bounds on a 2D spline
        double F(double[] x) => Math.Abs(x[0]) * Math.Sin(x[1]);
        var spline = new ChebyshevSpline(
            F,
            new[] { new[] { -1.0, 1.0 }, new[] { 0.0, Math.PI } },
            new[] { 15, 15 },
            new[] { new[] { 0.0 }, Array.Empty<double>() });
        spline.Build();

        // Integrate dim 0 with custom bounds, keep dim 1
        var result = spline.IntegrateOut((0, -0.5, 0.5));

        double val = result.Eval(new[] { 1.5 }, new[] { 0 });
        Assert.True(double.IsFinite(val));
    }

    [Fact]
    public void Integrate_AllDims_WithBounds()
    {
        // Full integration with custom bounds
        double F(double[] x) => Math.Abs(x[0]);
        var spline = new ChebyshevSpline(
            F, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });
        spline.Build();

        // Integrate with sub-interval bounds
        double val = spline.Integrate(new[] { (-0.5, 0.5) });

        // Integral of |x| from -0.5 to 0.5 = 2 * (0.5^2 / 2) = 0.25
        TestFixtures.AssertClose(0.25, val, rtol: 1e-8);
    }

    [Fact]
    public void Integrate_Partial_ReturnsDimensionReduction()
    {
        // 2D -> 1D partial integration
        double F(double[] x) => x[0] * x[0] + Math.Abs(x[1]);
        var spline = new ChebyshevSpline(
            F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 15, 15 },
            new[] { Array.Empty<double>(), new[] { 0.0 } });
        spline.Build();

        // Integrate dim 1 only
        var result = spline.IntegrateOut(1);
        Assert.IsType<ChebyshevSpline>(result);

        var spline1d = (ChebyshevSpline)result;
        double val = spline1d.Eval(new[] { 0.5 }, new[] { 0 });
        Assert.True(double.IsFinite(val));
    }

    [Fact]
    public void Integrate_1D_PartialBounds_SubsetOfPiece()
    {
        // f(x) = x^2 on [-1, 1] with knot at 0, integrate over [0.2, 0.8] (subset of one piece)
        var sp = new ChebyshevSpline(
            x => x[0] * x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });
        sp.Build();

        var result = sp.Integrate(new[] { (0.2, 0.8) });
        double expected = (0.8 * 0.8 * 0.8 - 0.2 * 0.2 * 0.2) / 3.0;
        Assert.IsType<double>(result);
        TestFixtures.AssertClose(expected, (double)result, rtol: 1e-10);
    }

    [Fact]
    public void Integrate_1D_PartialBounds_SpanMultiplePieces()
    {
        // f(x) = x^2 on [-1, 1] with knot at 0, integrate over [-0.5, 0.5]
        // This spans both pieces, exercising the overlap sum logic
        var sp = new ChebyshevSpline(
            x => x[0] * x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });
        sp.Build();

        var result = sp.Integrate(new[] { (-0.5, 0.5) });
        double expected = (0.5 * 0.5 * 0.5 + 0.5 * 0.5 * 0.5) / 3.0;
        Assert.IsType<double>(result);
        TestFixtures.AssertClose(expected, (double)result, rtol: 1e-10);
    }

    [Fact]
    public void Integrate_1D_BoundsOutsidePiece_NoOverlap()
    {
        // f(x) = x on [-1, 1] with knot at 0, integrate over [0.5, 1.0]
        // Only the second piece [0, 1] contributes, and partially
        var sp = new ChebyshevSpline(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });
        sp.Build();

        var result = sp.Integrate(new[] { (0.5, 1.0) });
        double expected = (1.0 * 1.0 - 0.5 * 0.5) / 2.0; // = 0.375
        Assert.IsType<double>(result);
        TestFixtures.AssertClose(expected, (double)result, rtol: 1e-10);
    }

    [Fact]
    public void Integrate_1D_PartialBounds_FullPieceCoincidence()
    {
        // Bounds exactly match a piece boundary [0, 1] — should use full integration path
        var sp = new ChebyshevSpline(
            x => x[0] * x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });
        sp.Build();

        var result = sp.Integrate(new[] { (0.0, 1.0) });
        double expected = 1.0 / 3.0;
        Assert.IsType<double>(result);
        TestFixtures.AssertClose(expected, (double)result, rtol: 1e-10);
    }

    [Fact]
    public void Integrate_Partial_1D_ReducesToScalar()
    {
        // Partial integration on all dims with bounds should return double
        var sp = new ChebyshevSpline(
            x => Math.Sin(x[0]),
            new[] { new[] { 0.0, Math.PI } }, new[] { 15 },
            new[] { new[] { Math.PI / 2 } });
        sp.Build();

        var result = sp.Integrate(new[] { (0.0, Math.PI) });
        // ∫₀^π sin(x) dx = 2
        Assert.IsType<double>(result);
        TestFixtures.AssertClose(2.0, (double)result, rtol: 1e-6);
    }

    [Fact]
    public void Integrate_2D_PartialDim_WithBounds()
    {
        // 2D spline, integrate dim 0 with partial bounds, keep dim 1
        var sp = new ChebyshevSpline(
            x => x[0] * x[0] + x[1],
            new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 1.0 } },
            new[] { 15, 11 },
            new[] { new[] { 0.0 }, Array.Empty<double>() });
        sp.Build();

        // Integrate dim 0 over [0.0, 1.0] (partial, only the right piece)
        var result = sp.IntegrateOut((0, 0.0, 1.0));
        // Result should be a ChebyshevSpline in 1D (dim 1)
        Assert.IsType<ChebyshevSpline>(result);
        var sp1d = (ChebyshevSpline)result;

        // At y=0.5: ∫₀¹ (x²+0.5) dx = 1/3 + 0.5 = 5/6
        double val = sp1d.Eval(new[] { 0.5 }, new[] { 0 });
        TestFixtures.AssertClose(5.0 / 6.0, val, rtol: 1e-6);
    }

    private static double[][] Cube(int d) =>
        Enumerable.Range(0, d).Select(_ => new[] { -1.0, 1.0 }).ToArray();

    [Theory]
    [InlineData(false, 1.0, 1.0)]
    [InlineData(true, 0.5, 0.25)]
    public void Automatic_spline_integrates_over_one_axis(bool partial, double below, double above)
    {
        static double F(double[] x) =>
            x[1] < 0 ? Math.Exp(x[0]) : Math.Exp(x[0]) * Math.Sin(12 * x[0]);
        var spline = new ChebyshevSpline(F, Cube(2), knots: [[], [0.0]], errorThreshold: 1e-8);
        spline.Build();
        Assert.Equal(2, spline.Pieces.Select(p => p!.NNodes[0]).Distinct().Count());

        var result = partial ? spline.IntegrateOut((1, -0.5, 0.25)) : spline.IntegrateOut(1);
        foreach (double x in new[] { -0.9, 0.1, 0.7 })
            Assert.Equal(Math.Exp(x) * (below + above * Math.Sin(12 * x)), result.Eval([x], [0]), 1e-7);
    }

    [Fact]
    public void Automatic_spline_integrates_when_two_axes_remain()
    {
        static double F(double[] x) =>
            x[2] < 0 ? x[0] + x[1] : Math.Sin(6 * x[0]) * Math.Cos(9 * x[1]);
        var spline = new ChebyshevSpline(F, Cube(3), knots: [[], [], [0.0]], errorThreshold: 1e-7);
        spline.Build();
        var result = spline.IntegrateOut(2);
        Assert.Equal(0.3 - 0.4 + Math.Sin(1.8) * Math.Cos(-3.6), result.Eval([0.3, -0.4], [0, 0]), 1e-6);
    }

    [Fact]
    public void Integrate_bounds_covering_one_dim_fully_and_another_partially()
    {
        // f(x, y) = x * y on [0, 2] x [0, 2], knot at x = 1.
        var spline = new ChebyshevSpline(
            x => x[0] * x[1],
            new[] { new[] { 0.0, 2.0 }, new[] { 0.0, 2.0 } },
            new[] { 6, 6 },
            new[] { new[] { 1.0 }, Array.Empty<double>() });
        spline.Build();

        // x spans every piece exactly; y is a strict sub-interval.
        double result = spline.Integrate(new[] { (0.0, 2.0), (0.5, 1.5) });

        // (int_0^2 x dx) * (int_0.5^1.5 y dy) = 2 * 1
        Assert.Equal(2.0, result, 12);
    }

    [Fact]
    public void Integrate_bounds_partial_in_knotted_dim_and_full_in_other()
    {
        var spline = new ChebyshevSpline(
            x => x[0] * x[1],
            new[] { new[] { 0.0, 2.0 }, new[] { 0.0, 2.0 } },
            new[] { 6, 6 },
            new[] { new[] { 1.0 }, Array.Empty<double>() });
        spline.Build();

        double result = spline.Integrate(new[] { (0.5, 1.5), (0.0, 2.0) });

        Assert.Equal(2.0, result, 12);
    }

    [Fact]
    public void Partial_integral_over_a_zero_width_interval_is_zero()
    {
        var spline = new ChebyshevSpline(
            x => Math.Abs(x[0]) + x[1] + 2, [[-1, 1], [-1, 1]], [5, 5], knots: [[0], []]);
        spline.Build();
        var result = spline.IntegrateOut((0, 0.5, 0.5));
        Assert.Equal(0.0, result.Eval([0.2]));
    }
}

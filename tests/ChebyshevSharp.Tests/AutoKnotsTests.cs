using ChebyshevSharp.Internal;
using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

// ======================================================================
// TestAutoKnots (Phase 6 Task 8)
// ======================================================================

public class TestAutoKnots
{
    [Fact]
    public void Test_abs_x_finds_knot_near_zero()
    {
        static double F(double[] p) => Math.Abs(p[0]);
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 8 });
        Assert.True(sp.NumPieces >= 2,
            $"Expected at least 2 pieces (knot near 0); got {sp.NumPieces}");
        var knots0 = sp.Knots[0];
        Assert.Contains(knots0, k => Math.Abs(k) < 0.05);
    }

    [Fact]
    public void Test_relu_finds_knot_near_half()
    {
        static double F(double[] p) => Math.Max(0.0, p[0] - 0.5);
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { 0.0, 1.0 } }, new[] { 8 });
        Assert.True(sp.NumPieces >= 2);
        var knots0 = sp.Knots[0];
        Assert.Contains(knots0, k => Math.Abs(k - 0.5) < 0.05);
    }

    [Fact]
    public void Test_2d_additive_abs_finds_knots_per_dim()
    {
        static double F(double[] p) => Math.Abs(p[0]) + Math.Abs(p[1]);
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 });
        Assert.True(sp.Knots[0].Length >= 1);
        Assert.True(sp.Knots[1].Length >= 1);
    }

    [Fact]
    public void Test_smooth_function_finds_no_knots()
    {
        static double F(double[] p) => p[0] * p[0];
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 8 });
        // Smooth function: |d²f| is constant, no spikes above threshold.
        Assert.Empty(sp.Knots[0]);
        Assert.Equal(1, sp.NumPieces);
    }

    [Fact]
    public void Test_high_threshold_finds_no_knots_for_abs()
    {
        // Threshold so high that even |x|'s spike is filtered out.
        static double F(double[] p) => Math.Abs(p[0]);
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 8 },
            thresholdFactor: 1000.0);
        Assert.Empty(sp.Knots[0]);
    }

    [Fact]
    public void Test_max_knots_per_dim_caps_count()
    {
        // f(x) with many bumps; cap at 1.
        static double F(double[] p) =>
            Math.Abs(p[0] - 0.2) + Math.Abs(p[0] - 0.5) + Math.Abs(p[0] - 0.8);
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { 0.0, 1.0 } }, new[] { 8 },
            maxKnotsPerDim: 1);
        Assert.True(sp.Knots[0].Length <= 1);
    }

    [Fact]
    public void Test_n_scan_points_too_small_throws()
    {
        static double F(double[] p) => p[0];
        Assert.Throws<ArgumentException>(() => ChebyshevSpline.AutoKnots(F,
            new[] { new[] { 0.0, 1.0 } }, new[] { 5 },
            nScanPoints: 2));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Test_threshold_factor_must_be_finite_and_positive(double thresholdFactor)
    {
        static double F(double[] p) => Math.Abs(p[0]);
        Assert.Throws<ArgumentException>(() => ChebyshevSpline.AutoKnots(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 8 },
            thresholdFactor: thresholdFactor));
    }

    [Fact]
    public void Test_function_returning_nan_throws()
    {
        static double F(double[] p) => double.NaN;
        Assert.Throws<ArgumentException>(() => ChebyshevSpline.AutoKnots(F,
            new[] { new[] { 0.0, 1.0 } }, new[] { 5 }));
    }

    [Fact]
    public void Test_null_function_throws_argument_null()
    {
        Assert.Throws<ArgumentNullException>(() => ChebyshevSpline.AutoKnots((Func<double[], double>)null!,
            new[] { new[] { 0.0, 1.0 } }, new[] { 5 }));
    }

    [Fact]
    public void Test_invalid_domain_is_rejected_before_scan()
    {
        int calls = 0;
        double F(double[] p)
        {
            calls++;
            return p[0];
        }

        Assert.Throws<ArgumentException>(() => ChebyshevSpline.AutoKnots(F,
            Array.Empty<double[]>(), new[] { 5 }));
        Assert.Equal(0, calls);
    }

    [Fact]
    public void Test_invalid_num_nodes_is_rejected_before_scan()
    {
        int calls = 0;
        double F(double[] p)
        {
            calls++;
            return p[0];
        }

        Assert.Throws<ArgumentException>(() => ChebyshevSpline.AutoKnots(F,
            new[] { new[] { 0.0, 1.0 } }, new[] { 0 }));
        Assert.Equal(0, calls);
    }

    [Fact]
    public void Test_max_knots_zero_returns_no_knot_spline()
    {
        // maxKnotsPerDim=0 means "no auto-knots, just build a single-piece spline".
        static double F(double[] p) => Math.Abs(p[0]);
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 8 },
            maxKnotsPerDim: 0);
        Assert.Empty(sp.Knots[0]);
        Assert.Equal(1, sp.NumPieces);
    }

    [Fact]
    public void Test_result_is_fully_functional()
    {
        // The returned ChebyshevSpline must Eval correctly.
        static double F(double[] p) => Math.Abs(p[0]);
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 16 });
        TestFixtures.AssertClose(0.5, sp.Eval(new[] { 0.5 }, new[] { 0 }), rtol: 1e-3, atol: 1e-3);
        TestFixtures.AssertClose(0.5, sp.Eval(new[] { -0.5 }, new[] { 0 }), rtol: 1e-3, atol: 1e-3);
    }
}

public class AutoKnotsTests
{
    [Fact]
    public void Test_constant_function_yields_no_knots()
    {
        // ScanForKnotsAlongDim's `if (meanD2 == 0) return Array.Empty<double>();` branch
        // — covers the early-return path when all 2nd differences are zero.
        static double F(double[] p) => 5.0;
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 8 });
        Assert.Empty(sp.Knots[0]);
    }

    [Fact]
    public void Test_max_knots_per_dim_zero_skips_scan_entirely()
    {
        // AutoKnots `if (maxKnotsPerDim == 0)` skip-branch — explicitly covers the
        // continue path before any ScanForKnotsAlongDim work.
        static double F(double[] p) => Math.Abs(p[0]) + Math.Abs(p[1]);
        var sp = ChebyshevSpline.AutoKnots(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 }, maxKnotsPerDim: 0);
        Assert.Empty(sp.Knots[0]);
        Assert.Empty(sp.Knots[1]);
    }

    public static TheoryData<Func<double[], double>, double[][], double[][]> Kinks => new()
    {
        { x => Math.Abs(x[0] - 0.3) + Math.Sin(x[0]), [[-1, 1]], [[0.3]] },
        { x => Math.Max(x[0] - 103.3, 0) * (1 + x[1]), [[50, 150], [0.1, 0.4]], [[103.3], []] },
        { x => Math.Abs(x[0] - 0.1) + Math.Abs(x[0] - 0.13), [[-1, 1]], [[0.1, 0.13]] },
        { x => (x[0] > 0.37 ? 1 : 0) + x[0], [[0, 1]], [[0.37]] },
        // Invisible on the line through the midpoint.
        { x => Math.Abs(x[0] - 0.3) * x[1], [[-1, 1], [-1, 1]], [[0.3], []] },
        // A weak kink on a curved background.
        { x => 0.1 * Math.Abs(x[0] - 0.3) + Math.Exp(x[0]), [[-1, 1]], [[0.3]] },
    };

    [Theory]
    [MemberData(nameof(Kinks))]
    public void KnotsLandOnTheKinks(Func<double[], double> f, double[][] domain, double[][] knots)
    {
        int n = domain.Length;
        var spline = ChebyshevSpline.AutoKnots(x => f(x), domain, Enumerable.Repeat(12, n).ToArray());
        for (int d = 0; d < n; d++)
        {
            Assert.Equal(knots[d].Length, spline.Knots[d].Length);
            for (int k = 0; k < knots[d].Length; k++)
                Assert.Equal(knots[d][k], spline.Knots[d][k], Math.Abs(knots[d][k]) * 1e-11);
        }
        var random = new Random(0);
        for (int i = 0; i < 200; i++)
        {
            double[] point = domain.Select(b => b[0] + (b[1] - b[0]) * random.NextDouble()).ToArray();
            Assert.Equal(f(point), spline.Eval(point, new int[n]), 1e-9);
        }
    }

    [Fact]
    public void NeighbouringKinksStayApart()
    {
        double[] centres = [-0.1, 0.05, 0.2];
        var spline = ChebyshevSpline.AutoKnots(
            x => centres.Sum(c => Math.Log(Math.Cosh(40 * (x[0] - c)))), [[-1, 1]], [10]);
        Assert.Equal(3, spline.Knots[0].Length);
        for (int i = 0; i < 3; i++) Assert.Equal(centres[i], spline.Knots[0][i], 1e-3);
    }

    [Fact]
    public void LinesEdgesAndMovingKinksGetNoKnots()
    {
        var random = new Random(0);
        foreach (double lo in Enumerable.Repeat(new[] { 0.0, 100, -3 }, 20).SelectMany(x => x))
        {
            double a = 2 * random.NextDouble() - 1, b = 2 * random.NextDouble() - 1;
            var line = ChebyshevSpline.AutoKnots(x => a * (x[0] - lo) + b, [[lo, lo + 1]], [4]);
            Assert.Empty(line.Knots[0]);
        }
        var steep = ChebyshevSpline.AutoKnots(x => Math.Exp(20 * x[0]), [[0, 1]], [10]);
        Assert.Empty(steep.Knots[0]);

        int calls = 0;
        var moving = ChebyshevSpline.AutoKnots(x =>
        {
            calls++;
            return Math.Max(x[0] + x[1], 0);
        }, [[-1, 1], [-1, 1]], [10, 10]);
        Assert.Empty(moving.Knots[0]);
        Assert.Empty(moving.Knots[1]);
        Assert.True(calls < 6_000, $"{calls} calls");
    }
}

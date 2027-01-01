using ChebyshevSharp.Internal;
using System;
using System.IO;
using Xunit;
using ChebyshevSharp;
using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

// Port of ref/PyChebyshev/tests/test_error_threshold.py (PyChebyshev v0.11)
// Tests added incrementally across Phase 1 tasks.
public class ErrorThresholdTests
{

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CappedFitRetainsObservedResidual(bool clone)
    {
        var a = new ChebyshevApproximation(p => 1 / (1 + 400 * p[0] * p[0]),
            [[-1, 1]], errorThreshold: 1e-8, maxN: 16);
        a.Build();
        double observed = Math.Abs(1 - a.Eval([0]));
        Assert.True(observed > 0.7);
        var copy = clone ? a.Clone() : RoundTrip(a, "json");
        Assert.Equal(observed, copy.ErrorEstimate(), tolerance: 1e-12);
    }

    private static ChebyshevApproximation RoundTrip(ChebyshevApproximation a, string format)
    {
        string path = Path.GetTempFileName();
        try
        {
            a.Save(path, format);
            return ChebyshevApproximation.Load(path);
        }
        finally { File.Delete(path); }
    }

    private static double T3(double x) => x * (4 * x * x - 3);

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void AdaptiveValidationStaysInsideOpenDomain(int dimensions)
    {
        double F(double[] p)
        {
            Assert.All(p, x => Assert.InRange(x, double.Epsilon, Math.BitDecrement(1.0)));
            return p.Sum();
        }
        var a = new ChebyshevApproximation(F,
            Enumerable.Range(0, dimensions).Select(_ => new[] { 0.0, 1.0 }).ToArray(),
            errorThreshold: 1e-6, maxN: dimensions == 1 ? 3 : 12);
        a.Build();
        Assert.Equal(0.25 * dimensions, a.Eval(Enumerable.Repeat(0.25, dimensions).ToArray()), 12);
    }

    [Fact]
    public void AdaptiveSplineCountsAllCalls()
    {
        int calls = 0;
        var spline = new ChebyshevSpline(p => { calls++; return p[0]; },
            [[-1, 1]], new int?[] { null }, [[0]], errorThreshold: 1e-6);
        spline.Build();
        Assert.Equal(calls, spline.TotalBuildEvals);
    }

    [Fact]
    public void CappedGridChecksOffNodeValues()
    {
        // T3 vanishes at all three roots but T3(1) = 1.
        var a = new ChebyshevApproximation(p => T3(p[0]), [[-1, 1]], errorThreshold: 1e-8, maxN: 3);
        a.Build();
        Assert.NotNull(a.BuildWarning);
        Assert.True(a.ErrorEstimate() >= 0.99);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void HiddenModesRefineWithoutRepeatingProbes(int dim)
    {
        var seen = new List<double>();
        double F(double[] p) { seen.Add(p[0]); return p.Aggregate(1.0, (v, x) => v * T3(x)); }
        var a = new ChebyshevApproximation(F,
            Enumerable.Range(0, dim).Select(_ => new[] { -1.0, 1.0 }).ToArray(), errorThreshold: 1e-8, maxN: 12);
        a.Build();
        Assert.Equal(1, a.Eval(Enumerable.Repeat(1.0, dim).ToArray()), 10);
        Assert.Equal(seen.Count, a.NEvaluations);
        if (dim == 1) Assert.Equal(seen.Count, seen.Distinct().Count());
    }

    [Fact]
    public void MixedGridRejectsInvalidCount() =>
        Assert.Throws<ArgumentException>(() => new ChebyshevApproximation(_ => 0,
            [[-1, 1], [-1, 1]], new int?[] { 0, null }, errorThreshold: 1e-4));

    [Fact]
    public void AdaptiveTimestampProbesStayInsideDomain()
    {
        const double lo = 1.7e9;
        double hi = lo + 64 * (Math.BitIncrement(lo) - lo);
        double Cubic(double[] p)
        {
            Assert.True(lo < p[0] && p[0] < hi);
            return Math.Pow(2 * ((p[0] - lo) / (hi - lo)) - 1, 3);
        }
        var a = new ChebyshevApproximation(Cubic, [[lo, hi]], errorThreshold: 0.1, maxN: 6);
        a.Build();
        Assert.Equal(6, a.NNodes[0]);
        Assert.Equal(-0.125, a.Eval([lo + (hi - lo) / 4]), tolerance: 1e-12);
    }

    [Fact]
    public void UnrepresentableLookaheadRejectedBeforeEndpointCall()
    {
        const double lo = 1.7e9;
        double hi = lo + 16 * (Math.BitIncrement(lo) - lo);
        double Constant(double[] p)
        {
            Assert.True(lo < p[0] && p[0] < hi);
            return 1;
        }
        var a = new ChebyshevApproximation(Constant, [[lo, hi]], errorThreshold: 0.1, maxN: 6);
        var error = Assert.Throws<ArgumentException>(() => a.Build());
        Assert.Contains("interior", error.Message);
    }

    [Fact]
    public void CappedValidationInterlacesRootsOnTranslatedIntervals()
    {
        var samples = new List<double>();
        var fit = new ChebyshevApproximation(p =>
        {
            samples.Add(p[0]);
            return p[0];
        }, [[2, 6]], errorThreshold: 1e-6, maxN: 3);
        fit.Build();
        // Roots are 4 - sqrt(3), 4, 4 + sqrt(3). Probe every gap once,
        // before the two irregular points.
        double[] edges = [2, 4 - Math.Sqrt(3), 4, 4 + Math.Sqrt(3), 6];
        for (int i = 1; i < edges.Length; i++)
            Assert.Single(samples.SkipLast(2), x => x > edges[i - 1] + 1e-12 && x < edges[i] - 1e-12);
    }
}

public class ConstructorValidation
{
    private static readonly Func<double[], double> Sin2D = x => Math.Sin(x[0]) + Math.Sin(x[1]);
    private static readonly double[][] UnitSq = new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } };

    [Fact]
    public void Test_explicit_n_unchanged()
    {
        var cheb = new ChebyshevApproximation(Sin2D, UnitSq, new[] { 11, 11 });
        Assert.Equal(new[] { 11, 11 }, cheb.NNodes);
        Assert.Null(cheb.ErrorThreshold);
    }

    [Fact]
    public void Test_error_threshold_only()
    {
        var cheb = new ChebyshevApproximation(Sin2D, UnitSq, nNodes: null, errorThreshold: 1e-6);
        Assert.Equal(1e-6, cheb.ErrorThreshold);
    }

    [Fact]
    public void Test_neither_n_nor_threshold_raises()
    {
        Assert.Throws<ArgumentException>(() =>
            new ChebyshevApproximation(Sin2D, UnitSq, nNodes: null, errorThreshold: null));
    }

    [Fact]
    public void Test_none_without_threshold_raises()
    {
        Assert.Throws<ArgumentException>(() =>
            new ChebyshevApproximation(Sin2D, UnitSq, nNodes: new int?[] { null, 11 }, errorThreshold: null));
    }

    [Fact]
    public void Test_max_n_default()
    {
        var cheb = new ChebyshevApproximation(Sin2D, UnitSq, nNodes: null, errorThreshold: 1e-6);
        Assert.Equal(64, cheb.MaxN);
    }

    [Fact]
    public void Test_max_n_custom()
    {
        var cheb = new ChebyshevApproximation(Sin2D, UnitSq, nNodes: null, errorThreshold: 1e-6, maxN: 128);
        Assert.Equal(128, cheb.MaxN);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(1)]
    [InlineData(0)]
    [InlineData(-1)]
    public void Test_max_n_below_minimum_raises(int badMaxN)
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            new ChebyshevApproximation(Sin2D, UnitSq, nNodes: null, errorThreshold: 1e-6, maxN: badMaxN));
        Assert.Contains("maxN must be at least 3", ex.Message);
    }

    [Fact]
    public void Test_max_n_equal_to_minimum_accepted()
    {
        var cheb = new ChebyshevApproximation(Sin2D, UnitSq, nNodes: null, errorThreshold: 1e-6, maxN: 3);
        Assert.Equal(3, cheb.MaxN);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-1e-6)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Test_error_threshold_must_be_finite_and_positive(double badThreshold)
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            new ChebyshevApproximation(Sin2D, UnitSq, nNodes: null, errorThreshold: badThreshold));
        Assert.Contains("errorThreshold must be finite and > 0", ex.Message);
    }
}

public class DoublingLoopTests
{
    private static readonly double[][] UnitSq = new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } };

    [Fact]
    public void Test_1d_converges()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]),
            new[] { new[] { -1.0, 1.0 } },
            nNodes: null, errorThreshold: 1e-8);
        cheb.Build();
        Assert.True(cheb.NNodes[0] <= 64);
        Assert.True(cheb.ErrorEstimate() <= 1e-8);
    }

    [Fact]
    public void Test_2d_auto_converges()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]) + Math.Sin(x[1]),
            UnitSq, nNodes: null, errorThreshold: 1e-6);
        cheb.Build();
        Assert.True(cheb.ErrorEstimate() <= 1e-6);
    }

    [Fact]
    public void Test_3d_auto_converges()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]) + Math.Sin(x[1]) + Math.Sin(x[2]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: null, errorThreshold: 1e-6);
        cheb.Build();
        Assert.True(cheb.ErrorEstimate() <= 1e-6);
    }

    [Fact]
    public void Test_semi_variable_respects_fixed_dims()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]) + Math.Sin(x[1]) + Math.Sin(x[2]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new int?[] { null, 15, 15 }, errorThreshold: 1e-6);
        cheb.Build();
        Assert.Equal(15, cheb.NNodes[1]);
        Assert.Equal(15, cheb.NNodes[2]);
    }

    [Fact]
    public void Test_already_accurate_stops_immediately()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0] + x[1],  // linear; exact at N=3
            UnitSq, nNodes: null, errorThreshold: 1e-6);
        cheb.Build();
        Assert.Equal(3, cheb.NNodes[0]);
        Assert.Equal(3, cheb.NNodes[1]);
    }

    [Fact]
    public void Test_tight_threshold_eventual()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Exp(-x[0] * x[0]),
            new[] { new[] { -2.0, 2.0 } },
            nNodes: null, errorThreshold: 1e-12);
        cheb.Build();
        Assert.True(cheb.ErrorEstimate() <= 1e-12);
    }

    [Fact]
    public void Test_max_n_cap_emits_warning_and_remains_usable()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(20 * x[0]) + Math.Cos(17 * x[0]),
            new[] { new[] { -1.0, 1.0 } },
            nNodes: null, errorThreshold: 1e-12, maxN: 16);
        cheb.Build();

        Assert.NotNull(cheb.BuildWarning);
        Assert.Contains("maxN", cheb.BuildWarning);
        Assert.True(cheb.NNodes[0] <= 16);
        double v = cheb.Eval(new[] { 0.1 }, new[] { 0 });
        Assert.True(double.IsFinite(v));
    }

    [Fact]
    public void Test_no_warning_when_threshold_met()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]) + Math.Sin(x[1]),
            UnitSq, nNodes: null, errorThreshold: 1e-6);
        cheb.Build();
        Assert.Null(cheb.BuildWarning);
    }

    [Fact]
    public void Test_rebuild_with_tighter_threshold_rebuilds_auto_dims()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]),
            new[] { new[] { -1.0, 1.0 } },
            nNodes: null, errorThreshold: 1e-4);
        cheb.Build();
        int nFirst = cheb.NNodes[0];
        Assert.True(cheb.ErrorEstimate() <= 1e-4);

        cheb.ErrorThreshold = 1e-10;
        cheb.Build();
        Assert.True(cheb.ErrorEstimate() <= 1e-10);
        Assert.True(cheb.NNodes[0] >= nFirst);
    }
}

public class ErrorEstimatePerDimTests
{
    [Fact]
    public void Test_per_dim_returns_one_entry_per_dimension()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]) + Math.Sin(x[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 11, 11 });
        cheb.Build();
        double[] perDim = cheb.ErrorEstimatePerDim();
        Assert.Equal(2, perDim.Length);
        Assert.All(perDim, e => Assert.True(e >= 0.0));
    }

    [Fact]
    public void Test_per_dim_sum_equals_error_estimate()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]) + Math.Sin(x[1]) + Math.Sin(x[2]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 9, 11, 13 });
        cheb.Build();
        double[] perDim = cheb.ErrorEstimatePerDim();
        double total = perDim.Sum();
        Assert.Equal(cheb.ErrorEstimate(), total, precision: 14);
    }

    [Fact]
    public void Test_per_dim_throws_before_build()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } },
            new[] { 5 });
        Assert.Throws<InvalidOperationException>(() => cheb.ErrorEstimatePerDim());
    }
}

public class ErrorThresholdPropertyTests
{
    [Fact]
    public void Test_returns_threshold_when_set()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]) + Math.Sin(x[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: null, errorThreshold: 1e-6);
        cheb.Build();
        Assert.Equal(1e-6, cheb.ErrorThreshold);
    }

    [Fact]
    public void Test_returns_null_when_not_set()
    {
        var cheb = new ChebyshevApproximation(
            x => Math.Sin(x[0]) + Math.Sin(x[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 11, 11 });
        cheb.Build();
        Assert.Null(cheb.ErrorThreshold);
    }
}

public class GetOptimalN1Tests
{
    [Fact]
    public void Test_returns_int_above_minimum()
    {
        int n = ChebyshevApproximation.GetOptimalN1(
            x => Math.Sin(x[0]),
            (-1.0, 1.0),
            errorThreshold: 1e-8);
        Assert.True(n >= 3 && n <= 64);
    }

    [Fact]
    public void Test_smooth_low_freq_small_n()
    {
        int n = ChebyshevApproximation.GetOptimalN1(
            x => x[0],
            (-1.0, 1.0),
            errorThreshold: 1e-10);
        Assert.Equal(3, n);
    }

    [Fact]
    public void Test_high_freq_larger_n()
    {
        int nLow = ChebyshevApproximation.GetOptimalN1(
            x => Math.Sin(x[0]) + Math.Cos(x[0]),
            (-1.0, 1.0), errorThreshold: 1e-8);
        int nHigh = ChebyshevApproximation.GetOptimalN1(
            x => Math.Sin(10 * x[0]) + Math.Cos(10 * x[0]),
            (-1.0, 1.0), errorThreshold: 1e-8);
        Assert.True(nHigh > nLow);
    }

    [Fact]
    public void Test_respects_max_n()
    {
        int n = ChebyshevApproximation.GetOptimalN1(
            x => Math.Sin(50 * x[0]) + Math.Cos(43 * x[0]),
            (-1.0, 1.0),
            errorThreshold: 1e-14,
            maxN: 8);
        Assert.Equal(8, n);
    }
}

public class SplineErrorThresholdTests
{
    private static readonly Func<double[], double> Sin2D = x => Math.Sin(x[0]) + Math.Sin(x[1]);

    [Fact]
    public void Test_1d_with_knot()
    {
        var spl = new ChebyshevSpline(
            x => Math.Abs(x[0]),
            new[] { new[] { -1.0, 1.0 } },
            nNodes: new int?[] { null },
            knots: new[] { new[] { 0.0 } },
            errorThreshold: 1e-6);
        spl.Build();
        foreach (var piece in spl.Pieces)
        {
            Assert.NotNull(piece);
            Assert.True(piece!.ErrorEstimate() <= 1e-6);
        }
    }

    [Fact]
    public void Test_2d_no_knots_matches_flat()
    {
        var spl = new ChebyshevSpline(
            Sin2D,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new int?[] { null, null },
            knots: new[] { Array.Empty<double>(), Array.Empty<double>() },
            errorThreshold: 1e-6);
        spl.Build();
        Assert.Single(spl.Pieces);
        Assert.True(spl.Pieces[0]!.ErrorEstimate() <= 1e-6);
    }

    [Fact]
    public void Test_explicit_n_still_works()
    {
        var spl = new ChebyshevSpline(
            x => Math.Abs(x[0]),
            new[] { new[] { -1.0, 1.0 } },
            nNodes: new int?[] { 15 },
            knots: new[] { new[] { 0.0 } });
        spl.Build();
        foreach (var piece in spl.Pieces)
            Assert.Equal(new[] { 15 }, piece!.NNodes);
    }

    [Fact]
    public void Test_spline_neither_n_nor_threshold_raises()
    {
        Assert.Throws<ArgumentException>(() =>
            new ChebyshevSpline(Sin2D, new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
                nNodes: (int?[]?)null, knots: null));
    }

    [Fact]
    public void Test_spline_max_n_below_minimum_raises()
    {
        Assert.Throws<ArgumentException>(() =>
            new ChebyshevSpline(Sin2D, new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
                nNodes: null, knots: null, errorThreshold: 1e-6, maxN: 2));
    }

    [Fact]
    public void Test_spline_knots_default_to_empty_per_dim()
    {
        var spl = new ChebyshevSpline(
            Sin2D, new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: null, knots: null, errorThreshold: 1e-6);
        Assert.Equal(2, spl.Knots.Length);
        Assert.Empty(spl.Knots[0]);
        Assert.Empty(spl.Knots[1]);
        spl.Build();
        Assert.Single(spl.Pieces);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-1e-6)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Test_spline_error_threshold_must_be_finite_and_positive(double badThreshold)
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            new ChebyshevSpline(
                Sin2D, new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
                nNodes: null, knots: null, errorThreshold: badThreshold));
        Assert.Contains("errorThreshold must be finite and > 0", ex.Message);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Test_with_special_points_error_threshold_must_be_finite_and_positive(double badThreshold)
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            ChebyshevSpline.WithSpecialPoints(
                x => Math.Abs(x[0]),
                new[] { new[] { -1.0, 1.0 } },
                specialPoints: new[] { new[] { 0.0 } },
                errorThreshold: badThreshold));
        Assert.Contains("errorThreshold must be finite and > 0", ex.Message);
    }
}

public class AutoNodeCountJsonTests
{
    [Fact]
    public void Test_save_load_roundtrip_auto_n()
    {
        string path = Path.GetTempFileName();
        try
        {
            var cheb = new ChebyshevApproximation(
                x => Math.Sin(x[0]),
                new[] { new[] { -1.0, 1.0 } },
                nNodes: null, errorThreshold: 1e-6);
            cheb.Build();
            cheb.Save(path);

            var loaded = ChebyshevApproximation.Load(path);
            Assert.Equal(cheb.NNodes, loaded.NNodes);
            Assert.Equal(cheb.OriginalNNodes.Length, loaded.OriginalNNodes.Length);
            Assert.Equal(cheb.OriginalNNodes[0], loaded.OriginalNNodes[0]);
            Assert.Equal(cheb.ErrorThreshold, loaded.ErrorThreshold);
            Assert.Equal(cheb.MaxN, loaded.MaxN);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}

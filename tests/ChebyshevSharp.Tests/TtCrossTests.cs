using ChebyshevSharp.Internal;

namespace ChebyshevSharp.Tests;

public class TtCrossTests
{
    [Theory]
    [InlineData(1e-16)]
    [InlineData(1e-200)]
    [InlineData(1e160)]
    public void CrossBuildDoesNotDependOnFunctionScale(double scale)
    {
        static double F(double[] x) => Math.Exp(0.4 * x[0] * x[1]) + Math.Sin(x[1] + 2 * x[2]) * x[0];
        var fit = new ChebyshevTT(x => scale * F(x), [[-1, 1], [-1, 1], [-1, 1]], [9, 9, 9],
            maxRank: 8, tolerance: 1e-8);
        fit.Build(1);
        double[] point = [0.3, -0.7, 0.6];
        Assert.Equal("tolerance", fit.CrossDiagnostics!.StopReason);
        Assert.Equal(F(point), fit.Eval(point) / scale, 1e-4);
    }

    [Fact]
    public void WeakRankTwoModeSurvivesTightTolerance()
    {
        var t = new ChebyshevTT(p => 1 + 8e-13 * p[0] * p[1],
            [[-1, 1], [-1, 1]], [6, 6], maxRank: 2, tolerance: 1e-14);
        t.Build(2);
        Assert.Equal(1.6e-12, t.Eval([1, 1]) - t.Eval([1, -1]), tolerance: 2e-14);
        Assert.Equal("tolerance", t.CrossDiagnostics!.StopReason);
    }

    [Fact]
    public void CrossBuildSurvivesUnfoldingLargerThanInt64()
    {
        // 8^21 columns on the first bond, but every unfolding has rank one.
        const int dim = 22;
        var tt = new ChebyshevTT(x => 1 + x[0],
            Enumerable.Range(0, dim).Select(_ => new[] { -1.0, 1.0 }).ToArray(),
            Enumerable.Repeat(8, dim).ToArray(), maxRank: 1);
        tt.Build(seed: 42);
        Assert.Equal(1.25, tt.Eval(Enumerable.Repeat(0.25, dim).ToArray()), 10);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(96)]
    public void CrossPreservesFourIndependentPolynomialModes(int seed)
    {
        // Any four distinct columns give an invertible Vandermonde system.
        static double Polynomial(double[] x)
        {
            double z = x[0] * x[1];
            return 1 + z + z * z + z * z * z;
        }
        var tt = new ChebyshevTT(Polynomial, [[-1, 1], [-1, 1]], [6, 6], maxRank: 4);
        tt.Build(seed: seed);
        foreach (double[] point in new double[][] { [0.3, -0.4], [-1, 1], [1, 1] })
            Assert.Equal(Polynomial(point), tt.Eval(point), 11);
    }

    [Theory]
    [InlineData(3, 6)]
    [InlineData(6, 9)]
    public void OppositeColumnsDoNotHideRankTwo(int n, int seed)
    {
        // Opposite y nodes give the same column. Other columns reveal rank two.
        var tt = new ChebyshevTT(x => x[0] + x[1] * x[1],
            [[-1, 1], [-1, 1]], [n, n], maxRank: 2);
        tt.Build(seed: seed);
        Assert.Equal(0.84, tt.Eval([0.2, 0.8]), 12);
    }

    [Fact]
    public void SmallImprovementThatMeetsToleranceIsKept()
    {
        static double F(double[] x) => x.Sum() + 0.1 * x[0] * x[1] * x[2]
            + 0.03 * x[1] * x[1] + 0.01 * x[0] * x[0] * x[2] * x[2];
        const double tolerance = 0.00175;
        var tt = new ChebyshevTT(F, [[-1, 1], [-1, 1], [-1, 1]], [4, 4, 4],
            maxRank: 2, maxSweeps: 1, tolerance: tolerance);
        tt.Build(seed: 5);
        double[] nodes = Enumerable.Range(0, 4).Select(i => Math.Cos((2 * i + 1) * Math.PI / 8)).ToArray();
        double error = 0, norm = 0;
        foreach (double a in nodes)
            foreach (double b in nodes)
                foreach (double c in nodes)
                {
                    double[] p = [a, b, c];
                    error += Math.Pow(tt.Eval(p) - F(p), 2);
                    norm += F(p) * F(p);
                }
        Assert.True(Math.Sqrt(error / norm) < tolerance);

        var report = Assert.IsType<CrossDiagnostics>(tt.CrossDiagnostics);
        Assert.Equal("tolerance", report.StopReason);
        Assert.Null(tt.BuildWarning);
        Assert.Equal(64, report.SelectionCount);
        Assert.Null(report.VerificationError);
        Assert.Equal(Math.Sqrt(error / norm), report.SelectionError, 13);
    }

    [Fact]
    public void SeparateSampleCanRejectAnApparentSuccess()
    {
        var tt = new ChebyshevTT(x => 1 / (1 + Math.Pow(x.Sum(), 2)),
            [[-1, 1], [-1, 1], [-1, 1]], [9, 9, 9], maxRank: 20, maxSweeps: 1, tolerance: 1e-8);
        tt.Build(seed: 15);
        var report = Assert.IsType<CrossDiagnostics>(tt.CrossDiagnostics);
        Assert.Equal("verification_failed", report.StopReason);
        Assert.Contains(report.StopReason, tt.BuildWarning);
        Assert.Equal(32, report.SelectionCount);
        Assert.Equal(32, report.VerificationCount);
        Assert.InRange(report.SelectionError, 0, 1e-14);
        Assert.InRange(report.VerificationError!.Value, 1e-4, 1e-3);
        tt.Build(method: "svd");
        Assert.Null(tt.CrossDiagnostics);
        Assert.Null(tt.BuildWarning);
    }

    [Fact]
    public void RejectedSuccessUsesTheRemainingSweeps()
    {
        // Only the upper right corner is nonzero. Seed 3 misses it during selection.
        static double F(double[] x) => x.Min() > 0.95 ? 1 : 0;
        var tt = new ChebyshevTT(F, [[-1, 1], [-1, 1]], [9, 9], maxRank: 2);
        tt.Build(seed: 3);
        double corner = Math.Cos(Math.PI / 18);
        Assert.Equal(1, tt.Eval([corner, corner]), 12);
        // 64 of the 81 grid points guide selection. The other 17 verify the fit.
        Assert.Equal(new CrossDiagnostics("tolerance", 0, 64, 0, 17), tt.CrossDiagnostics);
    }

    [Theory]
    [InlineData(1, "sweep_limit")]
    [InlineData(10, "stagnation")]
    public void RankCapPreventsConvergence(int sweeps, string reason)
    {
        var tt = new ChebyshevTT(x => 1 + 1e-4 * x[0] * x[1],
            [[-1, 1], [-1, 1]], [6, 6], maxRank: 1, maxSweeps: sweeps);
        tt.Build(seed: 0);
        var report = Assert.IsType<CrossDiagnostics>(tt.CrossDiagnostics);
        Assert.Equal(reason, report.StopReason);
        Assert.True(report.SelectionError > 1e-6);
        Assert.Contains(report.StopReason, tt.BuildWarning);
    }

    [Fact]
    public void IndependentVerificationAcceptsAnExactRankOneFit()
    {
        var fit = new ChebyshevTT(p => (1 + p[0]) * (2 + p[1]),
            [[-1, 1], [-1, 1]], [9, 9], maxRank: 1);
        fit.Build(seed: 0);
        var report = Assert.IsType<CrossDiagnostics>(fit.CrossDiagnostics);
        Assert.Equal("tolerance", report.StopReason);
        Assert.True(report.VerificationError < 1e-12);
        Assert.Equal(2.25, fit.Eval([0.5, -0.5]), 12);
    }

    [Fact]
    public void FixedSeedReproducesTheSampledGrid()
    {
        static HashSet<(double, double)> Sample()
        {
            var points = new HashSet<(double, double)>();
            var fit = new ChebyshevTT(p =>
            {
                points.Add((p[0], p[1]));
                return (1 + p[0]) * (2 + p[1]);
            }, [[-1, 1], [-1, 1]], [17, 19], maxRank: 1);
            fit.Build(seed: 42);
            return points;
        }
        var first = Sample();
        Assert.InRange(first.Count, 64, 17 * 19 - 1);
        Assert.True(first.SetEquals(Sample()));
    }

    [Fact]
    public void GroupingIndependentPairsReducesTheMiddleRank()
    {
        // Grouping (x,z) and (y,w) makes the middle unfolding an outer product.
        static double F(double[] p) => (1 + p[0] * p[2]) * (1 + p[1] * p[3]);
        var fit = ChebyshevTT.WithAutoOrder(F, [[-1, 1], [-1, 1], [-1, 1], [-1, 1]],
            [4, 4, 4, 4], maxRank: 4, seed: 42);
        Assert.Equal(1, fit.TtRanks[2]);
        double[] point = [0.2, 0.3, 0.4, 0.5];
        Assert.Equal(F(point), fit.Eval(point), 10);
    }
}

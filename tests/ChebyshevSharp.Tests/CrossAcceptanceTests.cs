namespace ChebyshevSharp.Tests;

public class CrossAcceptanceTests
{
    [Theory]
    [InlineData(3, 6)]
    [InlineData(6, 9)]
    public void OppositeColumnsDoNotHideRankTwo(int n, int seed)
    {
        // Opposite y nodes give the same column. Other columns reveal rank two.
        var tt = new ChebyshevTT(x => x[0] + x[1] * x[1], 2,
            [[-1, 1], [-1, 1]], [n, n], maxRank: 2);
        tt.Build(verbose: false, seed: seed);
        Assert.Equal(0.84, tt.Eval([0.2, 0.8]), 12);
    }

    [Fact]
    public void SmallImprovementThatMeetsToleranceIsKept()
    {
        static double F(double[] x) => x.Sum() + 0.1 * x[0] * x[1] * x[2]
            + 0.03 * x[1] * x[1] + 0.01 * x[0] * x[0] * x[2] * x[2];
        const double tolerance = 0.00175;
        var tt = new ChebyshevTT(F, 3, [[-1, 1], [-1, 1], [-1, 1]], [4, 4, 4],
            maxRank: 2, maxSweeps: 1, tolerance: tolerance);
        tt.Build(verbose: false, seed: 5);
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
        var tt = new ChebyshevTT(x => 1 / (1 + Math.Pow(x.Sum(), 2)), 3,
            [[-1, 1], [-1, 1], [-1, 1]], [9, 9, 9], maxRank: 20, maxSweeps: 1, tolerance: 1e-8);
        tt.Build(verbose: false, seed: 15);
        var report = Assert.IsType<CrossDiagnostics>(tt.CrossDiagnostics);
        Assert.Equal("verification_failed", report.StopReason);
        Assert.Contains(report.StopReason, tt.BuildWarning);
        Assert.Equal(32, report.SelectionCount);
        Assert.Equal(32, report.VerificationCount);
        Assert.InRange(report.SelectionError, 0, 1e-14);
        Assert.InRange(report.VerificationError!.Value, 1e-4, 1e-3);
        tt.Build(verbose: false, method: "svd");
        Assert.Null(tt.CrossDiagnostics);
        Assert.Null(tt.BuildWarning);
    }

    [Fact]
    public void RejectedSuccessUsesTheRemainingSweeps()
    {
        // Only the upper right corner is nonzero. Seed 3 misses it during selection.
        static double F(double[] x) => x.Min() > 0.95 ? 1 : 0;
        var tt = new ChebyshevTT(F, 2, [[-1, 1], [-1, 1]], [9, 9], maxRank: 2);
        tt.Build(verbose: false, seed: 3);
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
        var tt = new ChebyshevTT(x => 1 + 1e-4 * x[0] * x[1], 2,
            [[-1, 1], [-1, 1]], [6, 6], maxRank: 1, maxSweeps: sweeps);
        tt.Build(verbose: false, seed: 0);
        var report = Assert.IsType<CrossDiagnostics>(tt.CrossDiagnostics);
        Assert.Equal(reason, report.StopReason);
        Assert.True(report.SelectionError > 1e-6);
        Assert.Contains(report.StopReason, tt.BuildWarning);
    }
}
